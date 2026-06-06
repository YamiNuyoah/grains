# -*- coding: utf-8 -*-
'''
Created on 2016��10��6��

read and write CA file

@author: JackShen
'''

from numpy import *
import os
from pathlib import Path

try:
    from .mesh import *
    from .general_functions import *
    from .logWatcher import LogWatcher
except ImportError:
    from mesh import *
    from general_functions import *
    from logWatcher import LogWatcher


class CMaterial():
    
    def __init__(self, name):
        self.name = name
        
    def setALL(self, shearModulus, burgerVector, HAGBE, Q_RX, temp):
        self.shearModulus = shearModulus
        self.burgerVector = burgerVector
        self.highangleGBE = HAGBE*10
        self.highangleGBE2 = HAGBE
        self.Q_RX = Q_RX
        self.D0_alfa = 2.2e-4*exp(-122500/(C_R*temp))
        self.D_gb = 0.14*exp(-55.7e3*2.28/(C_R*temp))*10e-6/3.19
        #self.M_F_F = 0.429*exp(-120000/(C_R*temp))/temp
        self.M_F_F = 2.2e6*exp(-360000/(C_R*temp))                  #ref B Zhun, M MILITZER 2012(0.11C, 1.86Mn)-m4J-1s-1
        self.Ec = 5.4e6                                             #ref B Zhun, M MILITZER 2012(0.11C, 1.86Mn)-J/m3
        
        #debug 
        item = ["shear modulus: ", "burger's vector: ", "SRX activation E: ", "GB diffusivity: "]
        value = [self.shearModulus, self.burgerVector, self.Q_RX, self.D_gb]
        
        for index in range(len(item)):
            print(item[index], value[index])
            
    def updateData(self, temp):
        
        self.D0_alfa = 2.2e-4*exp(-122500/(C_R*temp))
        self.D_gb = 0.14*exp(-55.7e3*2.28/(C_R*temp))*10e-6/3.19
        self.M_F_F = 0.429*exp(-120000/(C_R*temp))/temp*C_SRX_MOBILITY_COEFF
        #self.M_F_F = 2.2e6*exp(-360000/(C_R*temp))                  #ref B Zhun, M MILITZER 2012(0.11C, 1.86Mn)-m4J-1s-1
        
    def setShearModulus(self, shearModulus):
        self.shearModulus = shearModulus
    def setBurgerVector(self, burgerVector):
        self.burgerVector = burgerVector
    def setHighangleGBE(self, HAGBE):
        self.highangleGBE = HAGBE
    def setQ_RX(self, Q_RX):
        self.Q_RX = Q_RX
        

        

class CAData():
    
    def __init__(self):
        #block of CAInfo
        self.CAinfoblockdata = None
        
        #block of CAModel
        self.modelblockdata = None
        
        #block of CA states
        self.lasttstep = None
        self.laststepstates = None
        self.currentstepstates = None
        self.currentstep = None
        self.timestamp = None
        self.TEMPstamp = None
        
        self.CAInfo = None
        
        self.startIndexes = [0]
        self.cellcount = None
        
        self.newfilepath = None
        self.cellcount = None
        
        self.celldensity = None
        
    def defineCAInfo(self, CAInfoblockdata):
        self.CAinfoblockdata = CAInfoblockdata
        
        #CA info data
        self.CAInfo = {}
        for line in self.CAinfoblockdata[1:-1]:
            item = line.split()[0]
            data = line.split()[1:]
            if item == "DOMAIN_SIZE" or item == "CELL_LENGTH":
                data = [float(each) for each in data]
                self.CAInfo[item] = data
            elif item == "DOMAIN_SHAPE":
                data = [int(each) for each in data]
                self.CAInfo[item] = data
        
    def defineModelData(self, modelblockdata):
        self.modelblockdata = modelblockdata
        
    def defineLaststepstates(self, laststepstates):
        self.laststepstates = laststepstates
        self.currentstep = 0
        
    def read_step_data(self, STEP):
        self.timestamp = None
        if STEP > self.laststep:
            print("error, step over range.")
        else:
            with open(self.CAfile) as inputf:
                inputf.seek(0)
    
                stateblockdata = []
                readstepdata = False
                self.currentstep = STEP
                
                for line in inputf:
                    if line[:-1] == "*STEP_" + str(STEP):
                        stateblockdata.append(line)
                        readstepdata = True
                    elif line[:-1] == "*STEP_" + str(STEP) + "_END":
                        stateblockdata.append(line)
                        break
                    elif readstepdata:
                        stateblockdata.append(line)
                
                #load step data
                self.currentstepstates = {}
                stateValues = []

                for line in stateblockdata[1:-1]:
                    if line[0] == "#":
                        if line[:5] == "#TIME":
                            self.timestamp = float(line.split()[1])
                        elif line[:5] == "#TEMP":
                            self.TEMPstamp = float(line.split()[1])

                    elif line.startswith("label"):
                        stateNames = line.split()[1:]
                    else:
                        strvalues = line.split()[1:]
                        numvalues = list(map(float, strvalues))
                        stateValues.append(numvalues)
                
                stateValues = array(stateValues)
                stateValues = stateValues.transpose()
                self.cellcount = len(stateValues[0])
                
                for index, item in enumerate(stateNames):
                    self.currentstepstates[item] = stateValues[index]
                    
                ##set data type
                self.currentstepstates = resetStateDatatype(self.currentstepstates)
                domainshape = tuple(self.CAInfo["DOMAIN_SHAPE"])
                
                self.currentstepstates = resetStateDatashape(self.currentstepstates, domainshape)
                
        
    def readCAfile(self, filepath):
        self.CAfile = filepath
        self.laststepstates = {}
        
        with open(filepath) as inputf:
            self.CAinfoblockdata = []
            self.modelblockdata = []
            readCAinfo = False
            readmodelinfo = False
            
            checkReadCAinfo = False
            checkReadModelinfo = False
            
            laststep = -1
            mIndex = 0
            
            self.laststep = -1
            
            
            for line in inputf:
                #CAinfo
                if line[:-1] == "*CA_INI":
                    readCAinfo = True
                    self.CAinfoblockdata.append(line)
                elif line[:-1] == "*CA_INI_END":
                    readCAinfo = False
                    checkReadCAinfo = True
                    self.CAinfoblockdata.append(line)
                elif readCAinfo:
                    self.CAinfoblockdata.append(line)
                #model info
                elif line[:-1] == "*NODE":
                    readmodelinfo = True
                    self.modelblockdata.append(line)
                    
                elif line[:-1] == "*ELEMENT END":
                    readmodelinfo = False
                    checkReadModelinfo = True
                    self.modelblockdata.append(line)
                elif readmodelinfo:
                    
                    self.modelblockdata.append(line)
                
                if checkReadCAinfo and checkReadModelinfo:
                    break
                
                mIndex += 1
            
            #lastline = tail(filepath, inputf)
            last5lines = LogWatcher.tail(filepath, 5)
            last5lines.reverse()
            
            for line in last5lines:
                if line[:6] == "*STEP_":
                    laststep = int(line.split("_")[1])
                    print("total steps: ", laststep)
                    
                    break
            
            else:
                print("error")
    
                    
            #CA info data
            self.CAInfo = {}
            for line in self.CAinfoblockdata[1:-1]:
                item = line.split()[0]
                data = line.split()[1:]
                if item == "DOMAIN_SIZE" or item == "CELL_LENGTH":
                    data = [float(each) for each in data]
                    self.CAInfo[item] = data
                elif item == "DOMAIN_SHAPE":
                    data = [int(each) for each in data]
                    self.CAInfo[item] = data
                    self.CAInfo[item] = data

            self.unitA = self.CAInfo["CELL_LENGTH"][0]*self.CAInfo["CELL_LENGTH"][1]       #unit in micrometers
                    
            if not laststep == -1:
                #read last step data
                inputf.seek(0)
                self.laststep = laststep
                self.lasttstep = laststep
                stateblockdata = []
                readstepdata = False
                self.currentstep = 0
                
                for line in inputf:
                    if line[:-1] == "*STEP_" + str(laststep):
                        stateblockdata.append(line)
                        readstepdata = True
                    elif line[:-1] == "*STEP_" + str(laststep) + "_END":
                        stateblockdata.append(line)
                        break
                    elif readstepdata:
                        stateblockdata.append(line)


                # load step data
                self.laststepstates = {}
                stateValues = []

                for line in stateblockdata[1:-1]:
                    if line[0] == "#":
                        if line[:5] == "#TIME":
                            self.timestamp = float(line.split()[1])
                        elif line[:5] == "#TEMP":
                            self.TEMPstamp = float(line.split()[1])

                    elif line.startswith("label"):
                        stateNames = line.split()[1:]
                    else:
                        strvalues = line.split()[1:]
                        numvalues = list(map(float, strvalues))
                        stateValues.append(numvalues)
                
                stateValues = array(stateValues)
                stateValues = stateValues.transpose()
                self.cellcount = len(stateValues[0])
                
                for index, item in enumerate(stateNames):
                    self.laststepstates[item] = stateValues[index]
                    
                ##set data type
                self.laststepstates = resetStateDatatype(self.laststepstates)
                domainshape = tuple(self.CAInfo["DOMAIN_SHAPE"])
                
                self.laststepstates = resetStateDatashape(self.laststepstates, domainshape)
                
                #debug
                print("End of Reading CA file")
    
    def readCAfile2(self, filepath):
        self.CAfile = filepath
        self.laststepstates = {}
        
        with open(filepath) as inputf:
            self.CAinfoblockdata = []
            self.modelblockdata = []
            readCAinfo = False
            readmodelinfo = False
            
            checkReadCAinfo = False
            checkReadModelinfo = False
            checkReadSteps = False
            
            laststep = -1
            mIndex = 0
            
            self.laststep = -1
            
            
            for line in inputf:
                #CAinfo
                if line[:-1] == "*CA_INI":
                    readCAinfo = True
                    self.CAinfoblockdata.append(line)
                elif line[:-1] == "*CA_INI_END":
                    readCAinfo = False
                    checkReadCAinfo = True
                    self.CAinfoblockdata.append(line)
                elif readCAinfo:
                    self.CAinfoblockdata.append(line)
                #model info
                elif line[:-1] == "*NODE":
                    readmodelinfo = True
                    self.modelblockdata.append(line)
                    
                    self.startIndexes.append(mIndex)
                elif line[:-1] == "*ELEMENT END":
                    readmodelinfo = False
                    checkReadModelinfo = True
                    self.startIndexes.append(mIndex + 1)
                    self.modelblockdata.append(line)
                elif readmodelinfo:
                    if line[:-1] == "*ELEMENT":
                        self.startIndexes.append(mIndex)
                    
                    self.modelblockdata.append(line)
                
                if checkReadCAinfo and checkReadModelinfo:
                    break
                
                mIndex += 1
            
            #lastline = tail(filepath, inputf)
            last5lines = LogWatcher.tail(filepath, 5)
            last5lines.reverse()
            
            for line in last5lines:
                if line[:6] == "*STEP_":
                    checkReadSteps = True
                    laststep = int(line.split("_")[1])
                    print("total steps: ", laststep)
                    
                    break
            
            else:
                print("error")
                
            #update start indexes
            cellcount = self.startIndexes[3] - self.startIndexes[2] - 1
            self.cellcount = cellcount
            Istart = self.startIndexes[3]
            
            for i in range(laststep):
                self.startIndexes.append(Istart+(cellcount+3)*(i+1))
    
                    
            #CA info data
            self.CAInfo = {}
            for line in self.CAinfoblockdata[1:-1]:
                item = line.split()[0]
                data = line.split()[1:]
                if item == "DOMAIN_SIZE" or item == "CELL_LENGTH":
                    data = [float(each) for each in data]
                    self.CAInfo[item] = data
                elif item == "DOMAIN_SHAPE":
                    data = [int(each) for each in data]
                    self.CAInfo[item] = data
                    
            self.unitA = self.CAInfo["CELL_LENGTH"][0]*self.CAInfo["CELL_LENGTH"][1]       #unit in micrometers
                    
            if not laststep == -1:
                #read last step data
                inputf.seek(0)
                self.laststep = laststep
                self.lasttstep = laststep
                stateblockdata = []
                readstepdata = False
                startAdjust = False
                self.currentstep = 0
                
                for index, line in enumerate(inputf):
                    if readstepdata:
                        stateblockdata.append(line)
                        
                        if index >= self.startIndexes[-1] + cellcount + 2:
                            if line[:-1] == "*STEP_" + str(laststep) + "_END":
                                break
                        
                    if index == self.startIndexes[-1]:
                        startAdjust = True
                    
                    if startAdjust:
                        if line[:-1] == "*STEP_" + str(laststep):
                            stateblockdata.append(line)
                            readstepdata = True
                            startAdjust = False
                    
                
                #load step data
                self.laststepstates = {}
                stateValues = []
                stateNames = stateblockdata[1].split()[1:]
                
                for line in stateblockdata[2:-1]:
                    if line[0] == "#": continue
                    strvalues = line.split()[1:]
                    numvalues = list(map(float, strvalues))
                    stateValues.append(numvalues)
                
                stateValues = array(stateValues)
                stateValues = stateValues.transpose()
                self.cellcount = len(stateValues[0])
                
                for index, item in enumerate(stateNames):
                    self.laststepstates[item] = stateValues[index]
                    
                ##set data type
                self.laststepstates = resetStateDatatype(self.laststepstates)
                domainshape = tuple(self.CAInfo["DOMAIN_SHAPE"])
                
                self.laststepstates = resetStateDatashape(self.laststepstates, domainshape)
                
                #debug
                print("End of Reading CA file")
                    
    def writeStepData(self, STEP, fil, items = None):
        
        lines = []
        
        line_step_start = "*STEP_" + str(STEP)
        lines.append(line_step_start)
        
        if items is not None:
            state_names = ["label"] + items
        else:
            state_names = ["label"] + list(self.laststepstates.keys())
            
        line_states_names = "    ".join(state_names)
        lines.append(line_states_names)
        
        self.cellcount = len(self.laststepstates[state_names[1]])
        
        cellshape = self.CAInfo["DOMAIN_SHAPE"]
        for i in range(cellshape[0]):
            for j in range(cellshape[1]):
                mlabel = str(i*cellshape[1]+j+1)
                mline = [mlabel]
                for state in state_names[1:]:
                    mline.append(str(self.laststepstates[state][i][j]))
                lines.append("    ".join(mline))
        
#         for i in range(self.cellcount):
#             mlabel = str(i+1)
#             mline = [mlabel]
#             for state in state_names[1:]:
#                 mline.append(str(self.laststepstates[state][i]))
#             lines.append("    ".join(mline))
        
        line_step_end = line_step_start+"_END"
        lines.append(line_step_end)
        
        mblock = "\n".join(lines)+"\n"
        
        fil.write(mblock)
        
    def writeStepData_t(self, STEP, fil, timestamp):
        
        lines = []
        
        line_step_start = "*STEP_" + str(STEP)
        lines.append(line_step_start)
        
        state_names = ["label"] + list(self.laststepstates.keys())
        line_states_names = "    ".join(state_names)
        lines.append(line_states_names)
        
        time_stamp = ["#TIME_STAMP", str(timestamp)]
        line_timestamp = "    ".join(time_stamp)
        lines.append(line_timestamp)
        
        self.cellcount = len(self.laststepstates[state_names[1]])
        
        cellshape = self.CAInfo["DOMAIN_SHAPE"]
        for i in range(cellshape[0]):
            for j in range(cellshape[1]):
                mlabel = str(i*cellshape[1]+j+1)
                mline = [mlabel]
                for state in state_names[1:]:
                    mline.append(str(self.laststepstates[state][i][j]))
                lines.append("    ".join(mline))
        
#         for i in range(self.cellcount):
#             mlabel = str(i+1)
#             mline = [mlabel]
#             for state in state_names[1:]:
#                 mline.append(str(self.laststepstates[state][i]))
#             lines.append("    ".join(mline))
        
        line_step_end = line_step_start+"_END"
        lines.append(line_step_end)
        
        mblock = "\n".join(lines)+"\n"
        
        fil.write(mblock)
        
    
    def writeStepData_t_T(self, STEP, fil, timestamp, TEMPstamp, items = None):
        
        lines = []
        
        line_step_start = "*STEP_" + str(STEP)
        lines.append(line_step_start)
        
        if items is not None:
            state_names = ["label"] + items
        else:
            state_names = ["label"] + list(self.laststepstates.keys())
        line_states_names = "    ".join(state_names)
        lines.append(line_states_names)
        
        time_stamp = ["#TIME_STAMP", str(timestamp)]
        line_timestamp = "    ".join(time_stamp)
        lines.append(line_timestamp)
        
        temperature_stamp = ["#TEMPERATURE_STAMP", str(TEMPstamp)]
        line_tempstamp = "    ".join(temperature_stamp)
        lines.append(line_tempstamp)
        
        self.cellcount = len(self.laststepstates[state_names[1]])
        
        cellshape = self.CAInfo["DOMAIN_SHAPE"]
        for i in range(cellshape[0]):
            for j in range(cellshape[1]):
                mlabel = str(i*cellshape[1]+j+1)
                mline = [mlabel]
                for state in state_names[1:]:
                    mline.append(str(self.laststepstates[state][i][j]))
                lines.append("    ".join(mline))
        
#         for i in range(self.cellcount):
#             mlabel = str(i+1)
#             mline = [mlabel]
#             for state in state_names[1:]:
#                 mline.append(str(self.laststepstates[state][i]))
#             lines.append("    ".join(mline))
        
        line_step_end = line_step_start+"_END"
        lines.append(line_step_end)
        
        mblock = "\n".join(lines)+"\n"
        
        fil.write(mblock)
                    
    def writeToFile(self, filepath, items = None):
        self.newfilepath = filepath
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        os.makedirs(os.path.dirname(str(filepath)), exist_ok=True)
        with open(filepath, "w") as outputf:
            for line in self.CAinfoblockdata:
                outputf.write(line)
                
            for line in self.modelblockdata:
                outputf.write(line)
                
            if self.currentstep is not None:
                #write STEP 0
                if self.CAInfo is None:
                    self.defineCAInfo(self.CAinfoblockdata)
                self.writeStepData(0, outputf, items)
                
        #debug
        print("combine new data to file: ", self.newfilepath)
        
    def eraseStepData(self, STEP, filepath):
        mstring = "*STEP_" + str(STEP)
        
        with open(filepath, 'r+') as fr, open(filepath, 'r+') as fw:
            for line in fr:
                x = line.find(mstring)
                if x == -1:
                    fw.write(line)
                else:
                    fw.truncate()
                    break
                
        print("erase data from STEP: ", STEP)
            
        
        
    def updatefile(self, STEP, filename, items = None):
        with open(filename, "a") as inputf:
            self.writeStepData(STEP, inputf, items)
            
        #debug
        print("updated results: STEP: ", STEP)
    
    def updatefile_t(self, STEP, filename, timestamp):
        with open(filename, "a") as inputf:
            self.writeStepData_t(STEP, inputf, timestamp)
            
        #debug
        print("updated results: STEP: ", STEP)
        
    def updatefile_t_T(self, STEP, filename, timestamp, TEMPstamp, items = None):
        with open(filename, "a") as inputf:
            self.writeStepData_t_T(STEP, inputf, timestamp, TEMPstamp, items)
            
        #debug
        print("updated results: STEP: ", STEP)
        
    def getPhaseFraction(self, phase):
        if 'cphase' in self.currentstepstates.keys():
            phase_state_tag = 'cphase'
        else:
            phase_state_tag = N_PHASE

        possPhase = self.currentstepstates[phase_state_tag]==phase
        shape = self.currentstepstates[phase_state_tag].shape
        
        fraction = float(sum(possPhase))/(shape[0]*shape[1])
        return fraction
    
    def getPhaseEffectiveRadius(self, phase):
        if 'cphase' in self.currentstepstates.keys():
            phase_state_tag = 'cphase'
        else:
            phase_state_tag = N_PHASE

        possPhase = self.currentstepstates[phase_state_tag]==phase
        effectiveA = possPhase.sum()*self.unitA
        effectiveR = sqrt(effectiveA/pi)
        
        return effectiveR
    
    def getCemEffectiveRadius(self):
        if 'cphase' in self.currentstepstates.keys():
            phase_state_tag = 'cphase'
        else:
            phase_state_tag = N_PHASE

        possPhase = self.currentstepstates[phase_state_tag]==C_PT_CEMENTITE
        carbonCem = self.currentstepstates[N_CONCENTRATION_CARBON][possPhase].sum()
        effectiveCemCount = carbonCem/6.67
        effectiveA = effectiveCemCount*self.unitA
        effectiveR = sqrt(effectiveA/pi)
        
        return effectiveR 
    
    def getCEM_GB_cell_count(self):
        pos1 = self.currentstepstates[N_PHASE]==C_PT_CEMENTITE
        pos2 = self.currentstepstates[N_PT_GB]>0
        pos = logical_and(pos1, pos2)
        
        cemcount = self.currentstepstates[N_CEM_FRACTION][pos].sum()
        
        return cemcount
        
        
        
    
    def getAverageConcentration2(self):
        if N_CONCENTRATION_CARBON in self.currentstepstates.keys():
            mAll = self.currentstepstates[N_CONCENTRATION_CARBON].sum()
            shape = self.currentstepstates[N_PHASE].shape
            
            fraction = mAll/(shape[0]*shape[1])
        else:
            fraction = 0
        return fraction
    
    def getAverageConcentration(self):
        if N_CONCENTRATION_CARBON2 in self.currentstepstates.keys(): 
            mAll = self.currentstepstates[N_CONCENTRATION_CARBON2].sum()+self.currentstepstates[N_CEM_FRACTION].sum()*6.67
            shape = self.currentstepstates[N_PHASE].shape
            
            fraction = mAll/(shape[0]*shape[1])
        else:
            fraction = 0
        return fraction
    
    def getSRXFraction(self):
        
        if N_SRX_FRACTION in self.currentstepstates.keys():
            SRXPhase = self.currentstepstates[N_PHASE][self.currentstepstates[N_SRX_FRACTION] > 0]
            
            if any(SRXPhase):
                phase = SRXPhase[0]
            else:
                phase = None
                
        else:
            phase = None
        
        if phase:
            #possPhase = self.currentstepstates[N_PHASE]==phase
            possPhase = self.currentstepstates[N_PHASE] != C_PT_NONE
            poss_alfa = self.currentstepstates[N_PHASE] == phase
        
            totalSRXf = self.currentstepstates[N_SRX_FRACTION][poss_alfa].sum()
            fraction = float(totalSRXf)/possPhase.sum()
        else:
            fraction = 0
        
        return fraction

    # def collect_model_info(self):
    #     dict_model_info = {}
    #     if self.CAInfo:
    #         domain_size = tuple([self.CAInfo['DOMAIN_SHAPE'][i]
    #                        * self.CAinfo['CELL_LENGTH'][i]
    #                        for i in range(len(self.CAInfo['DOMAIN_SHAPE']))])
    #         dict_model_info['domain info'] = {
    #             'domain size' : str(domain_size),
    #             'domain shape': str(self.CAInfo['DOMAIN_SHAPE']),
    #             'cell size'   : str(self.CAinfo['CELL_LENGTH'])
    #         }
    #
    #         dict_model_info['steps'] = str(self.)
    #         str_current_step = "microstructure_step_{}".format(self.currentstepdata['step'])
    #         dict_model_info[str_current_step] = self.get_model_phase_info(self.currentstepdata, self.domain_info)
    #
    #     return dict_model_info
        
        
        
class CADomain():
    
    def __init__(self, X1=None, X2=None, cellDensity=None):
        
        #domain is determined by two diagonal points
        
        if X1 and X2 and cellDensity:
        
            self.X1 = X1
            self.X2 = X2
            
            width = abs(X2[0]-X1[0])
            height = abs(X2[1]-X1[1])
            
            print("width, height:", width, height)
            
            #self.icount = int(height/cellDensity) + 1
            #self.jcount = int(width/cellDensity) + 1
            
            self.icount = int(round(height/cellDensity))
            self.jcount = int(round(width/cellDensity))
            
            self.idensity = height/float(self.icount)
            self.jdensity = width/float(self.jcount)
            
            self.width = width
            self.height = height
            
            self.meandensity = (self.idensity+self.jdensity)/2.0
            
            self.cellshape = (self.icount, self.jcount)
            self.unitArea = width*height/float(self.icount*self.jcount)
        
        self.currentSTEP = None
        #self.currentStates = None
        self.currentStates = {}
        self.CAData = None
        
        self.phases = []
        self.phases_fraction = []
        self.phase_concentration_c = []
        
        self.elementcentroids = None
        
    def manualDefine2(self, icount, jcount, idensity, jdensity):
        self.icount = icount
        self.jcount = jcount
        self.idensity = idensity
        self.jdensity = jdensity
        
        self.width = jcount*jdensity
        self.height = icount*idensity
        
        self.X1 = [0,0]
        self.X2 = [self.width, self.height]
        
        self.meandensity = (self.idensity+self.jdensity)/2.0
            
        self.cellshape = (self.icount, self.jcount)
        self.unitArea = self.width*self.height/float(self.icount*self.jcount)
        
        self.generate_nodes_elements()
        
            
    def manualDefine(self, CAData):
        
        self.CAData = CAData
        
        width = CAData.CAInfo["DOMAIN_SIZE"][0]
        height = CAData.CAInfo["DOMAIN_SIZE"][1]
        cellshape = CAData.CAInfo["DOMAIN_SHAPE"]
        celldensity = CAData.CAInfo["CELL_LENGTH"]
        
        self.X1 = [0,0]
        self.X2 = [width, height]
        
        self.width = width
        self.height = height
        self.cellshape = (cellshape[0], cellshape[1])
        self.icount = cellshape[0]
        self.jcount = cellshape[1]
        self.idensity = celldensity[0]
        self.jdensity = celldensity[1]
        
        self.meandensity = (self.idensity+self.jdensity)/2.0
        self.unitArea = width*height/float(self.icount*self.jcount)
        
        CAInfodatablock = self.CAData.CAinfoblockdata
        modeldatablock = self.CAData.modelblockdata
        STEP = self.CAData.laststep
        states = self.CAData.laststepstates
        
        self.loadResult(CAInfodatablock, modeldatablock, STEP, states)
        
        if N_PHASE in states.keys():
        
            self.getphasefraction()
            
            #self.update_GB_PTnucleation()
        
    def getphasefraction(self):
        self.phases = unique(self.currentStates[N_PHASE])
        
        for phase in self.phases:
            fraction = (self.currentStates[N_PHASE]==phase).sum()/float(self.icount*self.jcount)
            self.phases_fraction.append(fraction)
            
    def update_GB_PTnucleation(self):
        '''
        gb denote as phase1*10 + phase2
        '''
        self.currentStates[N_PT_GB][:] = 0
        for i in range(self.icount):
            for j in range(self.jcount):
                grain_state = self.currentStates[N_GRAIN][i][j]
                
                neighborhood = calculate_Moore_neighborhood(self.cellshape, [i, j])[:4]
                poss = (array(neighborhood).T[0], array(neighborhood).T[1])
                neighborgrains = self.currentStates[N_GRAIN][poss]
                
                c_phase = self.currentStates[N_PHASE][i][j]
                
                if any(neighborgrains != grain_state):
                    neighborgrains = neighborgrains[neighborgrains != grain_state]
                    grains = unique(neighborgrains)
                    phases = [c_phase]
                    
                    GB_state = 0
                    for ii in range(len(grains)):
                        pos_phase = self.currentStates[N_GRAIN] == grains[ii]
                        phase = self.currentStates[N_PHASE][pos_phase][0]
                        
                        phases.append(phase)
                    
                    phases = sorted(phases)
                    GB_state = "".join([str(item) for item in phases])
                    GB_state = int(GB_state)
                    
                    self.currentStates[N_PT_GB][i][j] = GB_state
                        
                    
        
        
        
    def loadResult(self, CAInfodatablock, modeldatablock, STEP, states):
        self.CAInfoblockdata = CAInfodatablock
        self.modelblockdata = modeldatablock
        
        ModelData = build_FE2D_mesh()
        ModelData.read_datablock(self.modelblockdata)
        
        self.nodesindex = reshape(ModelData.numpy_nodeindex, (self.cellshape[0]+1, self.cellshape[1]+1))
        self.nodescoord = reshape(ModelData.numpy_nodes, (self.cellshape[0]+1, self.cellshape[1]+1, 2))
        self.elementsindex = reshape(ModelData.numpy_elementindex, self.cellshape)
        self.elementsconnection = reshape(ModelData.numpy_elements, (self.cellshape[0], self.cellshape[1], 4))
        
        #states
        self.currentSTEP = STEP
        self.currentStates = states
        
    def modelScaling(self,mscale):
        self.width = self.width*mscale
        self.height = self.height*mscale
        
        self.idensity = self.idensity*mscale
        self.jdensity = self.jdensity*mscale
        
        self.nodescoord = self.nodescoord*mscale
        
        
    def writeModelblock(self):
        lines = []
        line_node_start = "*NODE\n"
        lines.append(line_node_start)
        nodesshape = self.nodesindex.shape
        
        for i in range(nodesshape[0]):
            for j in range(nodesshape[1]):
                listline = [self.nodesindex[i][j]]+list(self.nodescoord[i][j])
                m_line = "    ".join([str(item) for item in listline])+"\n"
                lines.append(m_line)
            
        line_node_end = "*NODE END\n"
        lines.append(line_node_end)
        
        line_element_start = "*ELEMENT\n"
        lines.append(line_element_start)
        
        for i in range(self.icount):
            for j in range(self.jcount):
                listline = [str(self.elementsindex[i][j])] + [str(item) for item in self.elementsconnection[i][j]]
                m_line = "    ".join(listline)+"\n"
                lines.append(m_line)
        
        line_element_end = "*ELEMENT END\n"
        lines.append(line_element_end)
        
        self.modelblockdata = lines
        
    def writeCAInfoblock(self):
        lines = []
        lines.append("*CA_INI\n")
        items = ["DOMAIN_SIZE", "DOMAIN_SHAPE", "CELL_LENGTH"]
        result = [(self.width, self.height), self.cellshape, (self.idensity, self.jdensity)]
        
        for i in range(len(items)):
            line = "    ".join([items[i]] + [str(result[i][0]), str(result[i][1])])+"\n"
            lines.append(line)
        lines.append("*CA_INI_END\n")
        
        self.CAInfoblockdata = lines
        
        
    def generate_nodes_elements(self):
        ##NOTE: node and element INDEX(LABEL) start from 1##
        #nodes(index,(x,y))
                
        ##implemented by numpy arrays
        self.nodesindex = full((self.icount+1, self.jcount+1), 0, dtype = int32)
        self.nodescoord = full((self.icount+1, self.jcount+1, 2), 0, dtype=float32)
        
        for i in range(self.cellshape[0]+1):
            for j in range(self.cellshape[1]+1):
                index = (self.cellshape[1]+1)*i+j+1
                x = self.X1[0] + self.jdensity * j
                y = self.X1[1] + self.idensity * i
                self.nodesindex[i][j] = index
                self.nodescoord[i][j] = [x,y]
                
        #elements(cells) [index, connectivity]
        self.elementsindex = full((self.icount, self.jcount), 0, dtype = int32)
        self.elementsconnection = full((self.icount, self.jcount, 4), 0, dtype = int32)
        
        for i in range(self.icount):
            for j in range(self.jcount):
                index = self.jcount*i+j+1
                node1 = (self.jcount+1)*i+j+1
                node2 = (self.jcount+1)*i+j+2
                node3 = (self.jcount+1)*(i+1)+j+2
                node4 = (self.jcount+1)*(i+1)+j+1 
                
                self.elementsindex[i][j] = index
                self.elementsconnection[i][j] = [node1, node2, node3, node4]
    
    def calculate_element_centroid(self):
        #centroid position (sum(x)/4, sum(y)/4)
        
        self.elementcentroids = zeros((self.icount, self.jcount, 2), dtype = float32)
        
        for i in range(self.icount):
            for j in range(self.jcount):
                element = self.elementsconnection[i][j]
                point1 = self.nodescoord[self.nodesindex == element[0]]
                point2 = self.nodescoord[self.nodesindex == element[1]]
                point3 = self.nodescoord[self.nodesindex == element[2]]
                point4 = self.nodescoord[self.nodesindex == element[3]]
            
                centroid = (point1+point2+point3+point4)/4
                
                self.elementcentroids[i][j] = centroid[0]
                
    def calculate_element_centroid2(self):
        #centroid position (sum(x)/4, sum(y)/4)
        print("calculating element centroid...")
        
        self.elementcentroids = zeros((self.icount, self.jcount, 2), dtype = float32)
        
        nodes1 = self.nodescoord[:-1, :-1, :]
        nodes2 = self.nodescoord[:-1, 1:, :]
        nodes3 = self.nodescoord[1:, 1:, :]
        nodes4 = self.nodescoord[1:, :-1, :]
        
        self.elementcentroids = (nodes1+nodes2+nodes3+nodes4)/4.0
        
                
    def calculate_element_centroid_unit(self):
        
        self.elementcentroids = self.nodescoord[:-1,:-1] + 0.5*self.idensity
        
                
    def updateStepdata(self, STEP, filename, items = None):
        
        self.CAData.laststepstates = self.currentStates
        self.CAData.updatefile(STEP, filename, items)
        
    def updateStepdata_t(self, STEP, filename, timestamp):
        
        self.CAData.laststepstates = self.currentStates
        self.CAData.updatefile_t(STEP, filename, timestamp)
        
    def updateStepdata_t_T(self, STEP, filename, timestamp, TEMPstamp, items = None):
        
        self.CAData.laststepstates = self.currentStates
        self.CAData.updatefile_t_T(STEP, filename, timestamp, TEMPstamp, items)
        
    def writeToCAFile(self, filename, items = None):
        self.writeModelblock()
        self.writeCAInfoblock()
        if self.CAData is None:
            self.CAData = CAData()
        self.CAData.CAinfoblockdata = self.CAInfoblockdata
        self.CAData.modelblockdata = self.modelblockdata 
        self.CAData.laststepstates = self.currentStates
        self.CAData.currentstep = 0
        
        self.CAData.writeToFile(filename, items)
        

if __name__ == "__main__":
    filepath = "D:\\CA_WP\\SRX\\F50+M50\\F50+M50.dat"
    
    mCAData = CAData()
    mCAData.readCAfile(filepath)
    
                    
                        
                    
                    
                
                    
                                    
        
        
