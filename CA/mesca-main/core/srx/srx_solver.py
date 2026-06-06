# -*- coding: utf-8 -*-
'''

'''

from numpy import *
import json
import numpy as np
import os
from pathlib import Path

from state_constants import *
from configurer.ca_config import CAConfig
from core.CAData import *
from core.general_functions import *

from multiprocessing import Pool

Delta_t = 5e-4


class SRX_SOLVER():

    def __init__(self, configFile, CAfile, outputDir):
        self.outputDir = Path(outputDir)
        self.CAfile = CAfile

        # read file
        self.CAData = CAData()
        self.CAData.readCAfile(self.CAfile)

        self.CAdomain = CADomain()
        self.CAdomain.manualDefine(self.CAData)

        # config
        self.CAConfig = CAConfig(configFile)
        self.projectName = self._read_project_name(configFile)
        self.SRXgrainstart = self.CAConfig.SRXgrainstart
        self.defineHeating_from_loadcase(self.CAConfig.primaryLoadcase)

        self.Lc = self.CAdomain.meandensity * 1.0e-6

        self.E0 = zeros(self.CAdomain.cellshape, dtype=float32)
        self.E00 = None

        self.GBE = zeros(self.CAdomain.cellshape, dtype=float32)

        # debug
        self.checknucleation = False

        # initialize state values
        initial_p = zeros(self.CAdomain.cellshape, dtype=float32)    # initial probability for SRX nucleation
        initial_SRX = zeros(self.CAdomain.cellshape, dtype=int32)    # initial state for SRX (0: non-SRX, 1: SRX)
        initial_SRXfraction = zeros(self.CAdomain.cellshape, dtype=float32)    # initial state for SRX fraction
        initial_coarseningfraction = zeros(self.CAdomain.cellshape, dtype=float32)    # initial state for grain coarsening
        initial_curvature = zeros(self.CAdomain.cellshape, dtype=float32)

        self.CAdomain.currentStates[N_PROBABILITY] = initial_p
        self.CAdomain.currentStates[N_SRX] = initial_SRX
        self.CAdomain.currentStates[N_SRX_FRACTION] = initial_SRXfraction
        self.CAdomain.currentStates[N_COARSENING_FRACTION] = initial_coarseningfraction
        self.CAdomain.currentStates[N_CELL_ENERGY] = self.E0
        self.CAdomain.currentStates[N_GB_ENERGY] = self.GBE
        self.CAdomain.currentStates[N_CEM_CURVATURE] = initial_curvature

        self.SRX_E_max = None
        self.pos_pinning = None

    @staticmethod
    def _read_project_name(config_file):
        config_path = Path(config_file)
        with config_path.open("r", encoding="utf-8") as fp:
            config_data = json.load(fp)
        return str(config_data.get("project_name") or config_path.stem)

    def defineHeating_isothermal(self, T, total_t):
        self.heatingMode = C_HEATING_ISOTHERMAL
        self.Ts = T
        self.T0 = T

        self.Tf = T

        self.totalTime = total_t

        self.initialT = T

    def defineHeating_isochronal(self, Ts, rateT, Tf):
        self.heatingMode = C_HEATING_ISOCHRONAL
        self.Ts = Ts
        self.initialT = Ts
        self.heatingRate = rateT
        self.Tf = Tf

        self.totalTime = (Tf - Ts) / rateT

    def defineHeating_mixed(self, Ts, T0, rateT, soakingT):
        self.heatingMode = C_HEATING_MIXED
        self.Ts = Ts
        self.T0 = T0
        self.heatingRate = rateT
        self.soakTime = soakingT

        self.isochronalTime = float(T0 - Ts) / rateT
        self.totalTime = self.soakTime + self.isochronalTime

    def defineHeating_from_loadcase(self, loadcase):
        mode = loadcase["mode"]
        if mode == "isothermal":
            self.defineHeating_isothermal(float(loadcase["temperature"]), float(loadcase["total_time"]))
        elif mode == "isochronal":
            self.defineHeating_isochronal(
                float(loadcase["start_temperature"]),
                float(loadcase["heating_rate"]),
                float(loadcase["end_temperature"]),
            )
        elif mode == "mixed":
            self.defineHeating_mixed(
                float(loadcase["start_temperature"]),
                float(loadcase["target_temperature"]),
                float(loadcase["heating_rate"]),
                float(loadcase["soaking_time"]),
            )
        else:
            raise ValueError(f"Unsupported thermal loadcase mode: {mode}.")

    def getCurrentTemperature(self, t):
        if self.heatingMode == C_HEATING_ISOCHRONAL:
            currentT = self.Ts + self.heatingRate * t
        elif self.heatingMode == C_HEATING_ISOTHERMAL:
            currentT = self.Ts
        elif self.heatingMode == C_HEATING_MIXED:
            if t <= self.isochronalTime:
                currentT = self.Ts + self.heatingRate * t
            else:
                currentT = self.T0

        return currentT

    def precalculation(self, phase):
        # add dislocation density
        self.CAConfig.activate_phase(phase)

        self.unitGBE = GB_energy2(self.CAConfig.boundary_energy, self.Lc)

        if self.CAConfig.SRX_enableGBE:
            self.calculateGBE(phase)
        self.calculateCellEnergy(phase)

        self.SRX_E_max = mean(self.CAdomain.currentStates[N_STRAIN_ENERGY])

        self.updatePhasePositions()

        E_max = self.CAdomain.currentStates[N_STRAIN_ENERGY].max()

        # pinning zone
        Ec = E_max * self.CAConfig.SRX_pinning_criticle
        self.pos_pinning = self.CAdomain.currentStates[N_STRAIN_ENERGY] >= Ec

        # debug
        print("max cell energy", self.CAdomain.currentStates[N_CELL_ENERGY].max())

    def updatePhasePositions(self):
        self.pos_phase = self.CAdomain.currentStates[N_PHASE] == self.CAConfig.phase_index
        self.pos_SRX_GB = logical_and(self.CAdomain.currentStates[N_PT_GB] > 0,
                                      self.CAdomain.currentStates[N_SRX] == C_RECRYSTALLIZED)

    def calculateGBE(self, phase):
        phaseindex = phase

        phasestates = self.CAdomain.currentStates[N_PHASE]
        orientationstates = self.CAdomain.currentStates[N_GRAIN]

        for i in range(self.CAdomain.icount):
            for j in range(self.CAdomain.jcount):
                # use von neumann neighborhood
                if phasestates[i][j] == phaseindex:

                    neighborhood = array(calculateMooreNeighborhood_NPBC(self.CAdomain.cellshape, [i, j])[:4])
                    morientation = orientationstates[i][j]

                    poss0 = sum(neighborhood != C_NEIGHBORHOOD_SKIP, 1) == 2
                    effNeighborhood = neighborhood[poss0]
                    poss1 = (effNeighborhood.T[0], effNeighborhood.T[1])

                    morientations = orientationstates[poss1]
                    position = morientations != morientation
                    GBcount = sum(position)

                    if GBcount:
                        # calculate GB energy
                        GB_E = GBcount * self.unitGBE

                        # update state
                        self.CAdomain.currentStates[N_GB_ENERGY][i][j] = GB_E

        # debug
        print("max GBE ", self.CAdomain.currentStates[N_GB_ENERGY].max())

    def calculateCellEnergy(self, phase):
        if N_STRAIN_ENERGY in self.CAdomain.currentStates.keys():
            self.CAdomain.currentStates[N_CELL_ENERGY][:] = self.CAdomain.currentStates[N_STRAIN_ENERGY]
        elif "OTHER" in self.CAdomain.currentStates.keys():
            # self.CAdomain.currentStates[N_CELL_ENERGY] = self.CAdomain.currentStates["OTHER"]*2e8*C_MOLE_VOLUME_FERRITE
            # self.CAdomain.currentStates[N_STRAIN_ENERGY]= self.CAdomain.currentStates["OTHER"]*2e8*C_MOLE_VOLUME_FERRITE
            self.CAdomain.currentStates[N_CELL_ENERGY] = self.CAdomain.currentStates[
                                                             "OTHER"] * C_MOLE_VOLUME_FERRITE
            self.CAdomain.currentStates[N_STRAIN_ENERGY] = self.CAdomain.currentStates[
                                                               "OTHER"] * C_MOLE_VOLUME_FERRITE
        if self.CAConfig.SRX_enableGBE:
            self.CAdomain.currentStates[N_CELL_ENERGY] += self.CAdomain.currentStates[N_GB_ENERGY]

        poss = self.CAdomain.currentStates[N_PHASE] != phase

        pos = logical_and(self.CAdomain.currentStates[N_PHASE] == phase,
                          self.CAdomain.currentStates[N_CELL_ENERGY] == 0)

        if any(pos):
            print("0 energy occured in the initial deformed derrite.")
            pos1 = logical_and(self.CAdomain.currentStates[N_PHASE] == phase,
                               self.CAdomain.currentStates[N_CELL_ENERGY] > 0)
            E0 = min(self.CAdomain.currentStates[N_CELL_ENERGY][pos1])
            self.CAdomain.currentStates[N_CELL_ENERGY][pos] = E0

        # update cell energy
        self.CAdomain.currentStates[N_STRAIN_ENERGY][poss] = 0
        self.CAdomain.currentStates[N_CELL_ENERGY][poss] = 0

        self.E00 = copy(self.CAdomain.currentStates[N_CELL_ENERGY])

    def calculateNucleationP(self):

        Ec1 = self.E00.max() * self.CAConfig.SRX_criticle_ratio1
        # Ec2 = self.SRX_E_max*self.CAConfig.SRX_criticle_ratio2
        Ec2 = self.E00.max() * self.CAConfig.SRX_criticle_ratio2

        N_1 = self.CAConfig.SRX_nucleation_ratio1
        N_2 = self.CAConfig.SRX_nucleation_ratio2

        C0 = self.CAConfig.SRX_C0
        C1 = C0 * N_1
        C2 = C0 * N_2

        E = self.CAdomain.currentStates[N_CELL_ENERGY]
        Q = self.CAConfig.SRX_Q
        T = self.current_T
        Lc = self.Lc
        delta_t = self.currentTimestep

        probabilities = nucleationProbability1(C2, C1, E, Ec1, Ec2, Q, T, Lc, delta_t)
        probabilities = np.nan_to_num(probabilities, nan=0.0, posinf=1.0, neginf=0.0)
        probabilities = np.clip(probabilities, 0.0, 1.0).astype(np.float32)

        self.CAdomain.currentStates[N_PROBABILITY] = probabilities

    def findSRXswitchingGrain(self, neighborhood):
        result = {}
        for index, cell in enumerate(neighborhood):
            if not (cell[0] == C_NEIGHBORHOOD_SKIP or cell[1] == C_NEIGHBORHOOD_SKIP):
                if self.CAdomain.currentStates[N_SRX][cell[0]][cell[1]] == 2:
                    if not self.CAdomain.currentStates[N_GRAIN][cell[0]][cell[1]] in result:
                        result[self.CAdomain.currentStates[N_GRAIN][cell[0]][cell[1]]] = \
                        ISOTROPIC_SWITCHING_PROBABILITY[index // 4]
                    else:
                        tmp_p1 = result[self.CAdomain.currentStates[N_GRAIN][cell[0]][cell[1]]]
                        result[self.CAdomain.currentStates[N_GRAIN][cell[0]][cell[1]]] = 1.0 - (1.0 - tmp_p1) * (
                                    1.0 - ISOTROPIC_SWITCHING_PROBABILITY[index // 4])

        result = sorted(result.items(), key=lambda d: d[1], reverse=True)
        if not result:
            for cell in neighborhood:
                if cell[0] != C_NEIGHBORHOOD_SKIP and cell[1] != C_NEIGHBORHOOD_SKIP:
                    return self.CAdomain.currentStates[N_GRAIN][cell[0]][cell[1]]
            return 0
        return result[0][0]

    def getAdaptiveTimestep(self):
        if self.CAConfig.enableAdaptiveTimestep:
            if self.heatingMode == C_HEATING_MIXED:

                if self.current_T < self.T0 - 10:

                    maxTimestep = MAX_TEMPERATURE_STEP / self.heatingRate
                else:
                    maxTimestep = 2.0 / self.heatingRate
            elif self.heatingMode == C_HEATING_ISOCHRONAL:
                maxTimestep = MAX_TEMPERATURE_STEP / self.heatingRate

            else:
                maxTimestep = 0

            # maxP = self.CAdomain.currentStates[N_CELL_ENERGY].max()
            maxP = self.CAdomain.currentStates[N_STRAIN_ENERGY].max()

            # coarseningMaxP = max(self.CAdomain.currentStates[N_CEM_CURVATURE])*self.CAConfig.boundary_energy*1.0e6*C_MOLE_VOLUME_GAMA

            # maxv = max([maxP,coarseningMaxP]) * self.phase_mobility
            maxv = maxP * self.phase_mobility
            self.maxTimestep = self.CAConfig.maxStepFraction * self.Lc / maxv

            if maxTimestep != 0:
                if self.maxTimestep > maxTimestep:
                    self.maxTimestep = maxTimestep

            self.currentTimestep = self.maxTimestep

            print("Time step: ", self.currentTimestep, "max: ", maxTimestep, "Temperature: ", self.current_T, "maxE: ",
                  maxP)
        else:
            self.currentTimestep = self.CAConfig.fixedTimestep
            print("Time step: ", self.currentTimestep, "Temperature: ", self.current_T)

    def updateResultFile(self, cstep, current_t, current_T):
        checkSave = False

        if self.heatingMode == C_HEATING_ISOCHRONAL:
            if current_T - self.lastSaveStep_T >= self.CAConfig.maxSaveTempStep:
                checkSave = True
        elif self.heatingMode == C_HEATING_ISOTHERMAL:
            if current_t - self.lastSaveStep_t >= self.CAConfig.maxSaveTimeStep:
                checkSave = True
        elif self.heatingMode == C_HEATING_MIXED:
            if current_T < self.T0:
                if current_T - self.lastSaveStep_T >= self.CAConfig.maxSaveTempStep:
                    checkSave = True
            else:
                if current_t - self.lastSaveStep_t >= self.CAConfig.maxSaveTimeStep:
                    checkSave = True

        if cstep % self.CAConfig.resultOutputFrequency == 0:
            checkSave = True

        if checkSave:
            mstep = self.lastSaveStep + 1
            self.lastSaveStep = mstep
            self.lastSaveStep_T = self.current_T
            self.lastSaveStep_t = self.current_t

            # updateGB_NPBC(self.CAdomain)
            self.CAdomain.updateStepdata_t_T(mstep, self.resultfile, self.current_t, self.current_T)
            self.write_output_variable_arrays(mstep)

            # 训练数据生成阶段先不要每帧画 PNG，太慢
            # compact 抽帧完成后，再只给 selected frames 生成 PNG
            # self.write_srx_visualization(mstep)

            self.write_step_time(mstep, self.current_t)
            self.INC = mstep

            print("STEP: ", mstep, "current time: ", self.current_t, "T: ", current_T)
            return True

        return False

    def get_step_time_file(self):
        return Path(self.resultfile).parent / f"{self.projectName}_time.txt"

    def initialize_step_time_file(self):
        time_file = self.get_step_time_file()
        with time_file.open("w", encoding="utf-8") as outputf:
            outputf.write(f"{0:07d} {0.0:.6f} {self.calculate_total_srx_fraction():.6f}\n")

    def write_step_time(self, step, current_t):
        time_file = self.get_step_time_file()
        with time_file.open("a", encoding="utf-8") as outputf:
            outputf.write(
                f"{int(step):07d} {float(current_t):.6f} {self.calculate_total_srx_fraction():.6f}\n"
            )

    def calculate_total_srx_fraction(self):
        if N_SRX_FRACTION not in self.CAdomain.currentStates or N_PHASE not in self.CAdomain.currentStates:
            return 0.0

        phase_state = self.CAdomain.currentStates[N_PHASE]
        phase_cells = phase_state == self.CAConfig.enabledPhase
        total_cells = int(np.sum(phase_cells))
        if total_cells == 0:
            return 0.0

        srx_fraction = self.CAdomain.currentStates[N_SRX_FRACTION]
        return float(np.sum(srx_fraction[phase_cells])) / float(total_cells)

    def write_output_variable_arrays(self, step):
        output_stem = Path(self.resultfile).stem
        output_dir = Path(self.resultfile).parent

        for state_name in self.CAConfig.outputVariables:
            if state_name not in self.CAdomain.currentStates:
                continue

            output_path = output_dir / f"{output_stem}_step{step:04d}_{state_name}.npy"
            np.save(output_path, np.asarray(self.CAdomain.currentStates[state_name]))

    def write_srx_visualization(self, step):
        if N_SRX not in self.CAdomain.currentStates or N_PT_GB not in self.CAdomain.currentStates:
            return

        try:
            import matplotlib.pyplot as plt
            from matplotlib.colors import ListedColormap
        except ImportError as exc:
            raise ImportError("Saving SRX PNG output requires matplotlib.") from exc

        srx_state = np.asarray(self.CAdomain.currentStates[N_SRX])
        gb_state = np.asarray(self.CAdomain.currentStates[N_PT_GB])

        output_stem = Path(self.resultfile).stem
        output_dir = Path(self.resultfile).parent
        output_path = output_dir / f"{output_stem}_step{step:04d}_srx.png"

        fig, ax = plt.subplots(figsize=(8, 8), dpi=150)

        gb_background = np.where(gb_state > 0, 1.0, 0.0)
        ax.imshow(gb_background, cmap="Greys", origin="lower", interpolation="nearest")

        srx_cmap = ListedColormap(
            [
                (0.0, 0.0, 0.0, 0.0),   # deformed: transparent
                (1.0, 0.65, 0.0, 0.85), # front: orange
                (0.0, 0.7, 0.2, 0.9),   # recrystallized: green
            ]
        )
        ax.imshow(
            srx_state,
            cmap=srx_cmap,
            vmin=0,
            vmax=2,
            origin="lower",
            interpolation="nearest",
        )

        ax.set_title(f"SRX step {step}")
        ax.set_xlabel("cell column")
        ax.set_ylabel("cell row")
        fig.tight_layout()
        fig.savefig(output_path, bbox_inches="tight")
        plt.close(fig)

    def updateMaterialData(self, temperature):
        self.phase_mobility = calculateMobility1(
            self.CAConfig.mobilityScale,
            self.CAConfig.mobilityCoeff,
            self.CAConfig.mobilityQ,
            temperature,
        )

    ###################################################################################################################
    ###########################MAIN BELOW##############################################################################
    ###################################################################################################################

    def updateSRXCurvature(self):
        self.updatePhasePositions()
        pos = self.pos_SRX_GB

        self.CAdomain.currentStates[N_CEM_CURVATURE][:] = 0

        if any(pos):
            grains = unique(self.CAdomain.currentStates[N_GRAIN][pos])

            for ii in range(len(grains)):
                grain = grains[ii]

                pos0 = where(logical_and(pos, self.CAdomain.currentStates[N_GRAIN] == grain))
                mRadius = sqrt((self.CAdomain.currentStates[N_GRAIN] == grain).sum() / pi)
                if mRadius < 1.0: mRadius = 1.0

                icenter = (max(pos0[0]) + min(pos0[0])) / 2.0
                jcenter = (max(pos0[1]) + min(pos0[1])) / 2.0

                pos0_ij = array(pos0).T
                distance_center = sqrt(sum((pos0_ij - array([icenter, jcenter])) ** 2, 1))

                min_distance = min(distance_center)

                N_range0 = int(min_distance)
                if N_range0 < 2: N_range0 = 2

                N_Ref = (1 + 2 * N_range0) ** 2
                N_Flat = (1 + 2 * N_range0) * (1 + N_range0)
                N_Criticle = 1 + (1 + 2 * N_range0) * N_range0

                if min_distance <= 0: min_distance = 1.0
                r_ref = min_distance * self.Lc
                # r_ref = mRadius*self.Lc

                for jj in range(len(pos0[0])):
                    i = pos0[0][jj]
                    j = pos0[1][jj]

                    neighborhood2r = array(
                        calculateNthNeighborhoodNumpy_NPBC(self.CAdomain.cellshape, [i, j], N_range0)).T

                    poss0 = sum(neighborhood2r != C_NEIGHBORHOOD_SKIP, 1) == 2
                    effNeighborhood = neighborhood2r[poss0]
                    poss1 = (effNeighborhood.T[0], effNeighborhood.T[1])

                    possPhase = self.CAdomain.currentStates[N_PHASE][poss1] == C_PT_FERRITE
                    phaseNeighborhood = effNeighborhood[possPhase]

                    if any(phaseNeighborhood):
                        poss2 = (phaseNeighborhood.T[0], phaseNeighborhood.T[1])

                        cgrain = self.CAdomain.currentStates[N_GRAIN][i][j]

                        possGrain = self.CAdomain.currentStates[N_GRAIN][poss2] == cgrain
                        if any(possGrain):
                            Ngrains = 1 + sum(possGrain)
                        else:
                            Ngrains = 1

                        mCurvature = (N_Flat - Ngrains) * self.CAConfig.curvatureCoeffA / (N_Ref * r_ref * 1.0e6)

                        #####need more consideration
                        # if mCurvature > 100.0: mCurvature = 100.0
                        #########################################################

                        self.CAdomain.currentStates[N_CEM_CURVATURE][i][j] = mCurvature

    def Nucleation(self, phase):
        print("nucleating....")

        self.calculateNucleationP()

        print("max probility: ", self.CAdomain.currentStates[N_PROBABILITY].max())

        # update RX state
        # RX_state = zeros(self.CAdomain.cellshape, dtype = int8)
        pos1 = self.CAdomain.currentStates[N_PHASE] == phase
        pos2 = self.CAdomain.currentStates[N_SRX] == C_DEFORMED

        pos = logical_and(pos1, pos2)

        if any(pos):
            pos0 = where(pos)

            for ii in range(len(pos0[0])):
                i = pos0[0][ii]
                j = pos0[1][ii]

                p_N = self.CAdomain.currentStates[N_PROBABILITY][i][j]
                p_N = float(np.clip(np.nan_to_num(p_N, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0))
                if p_N > 0:
                    if random.random() < p_N:
                        # debug
                        # print "nucleation happened!"

                        self.CAdomain.currentStates[N_SRX][i][j] = C_RECRYSTALLIZED
                        self.CAdomain.currentStates[N_SRX_FRACTION][i][j] = 1.0
                        # update states
                        ##dislocation
                        self.CAdomain.currentStates[N_STRAIN_ENERGY][i][j] = 0
                        #                         self.CAdomain.currentStates[N_GB_ENERGY][i][j] = 4*self.unitGBE
                        self.CAdomain.currentStates[N_CELL_ENERGY][i][j] = 0

                        ##neighboring cell states(GBE & cell E)
                        neighborhood = calculateMooreNeighborhood_NPBC(self.CAdomain.cellshape, [i, j])

                        if self.CAConfig.SRX_enableGBE and False:

                            self.CAdomain.currentStates[N_GB_ENERGY][i][j] = 4 * self.unitGBE
                            self.CAdomain.currentStates[N_CELL_ENERGY][i][j] = 4 * self.unitGBE

                            neighborhoods = neighborhood[:4]
                            for cell in neighborhoods:
                                if not (cell[0] == C_NEIGHBORHOOD_SKIP or cell[1] == C_NEIGHBORHOOD_SKIP):

                                    if self.CAdomain.currentStates[N_GRAIN][cell[0]][cell[1]] == \
                                            self.CAdomain.currentStates[N_GRAIN][i][j]:
                                        self.CAdomain.currentStates[N_GB_ENERGY][cell[0]][cell[1]] += self.unitGBE
                                        self.CAdomain.currentStates[N_CELL_ENERGY][cell[0]][cell[1]] += self.unitGBE

                        ##orientation
                        self.CAdomain.currentStates[N_GRAIN][i][j] = self.SRXgrainstart
                        self.SRXgrainstart += 1

                        # update GB
                        updateCellGB([i, j], neighborhood[:4], self.CAdomain.currentStates[N_PHASE],
                                     self.CAdomain.currentStates[N_GRAIN],
                                     self.CAdomain.currentStates[N_PT_GB], 1)

                        # update front

                        for cell1 in neighborhood:
                            if not (cell1[0] == C_NEIGHBORHOOD_SKIP or cell1[1] == C_NEIGHBORHOOD_SKIP):
                                if self.CAdomain.currentStates[N_SRX][cell1[0]][cell1[1]] == C_DEFORMED and \
                                        self.CAdomain.currentStates[N_PHASE][cell1[0]][cell1[1]] == phase:
                                    self.CAdomain.currentStates[N_SRX][cell1[0]][cell1[1]] = C_SRX_FRONT

    def grow_F(self, phase):
        '''
        SRX grain growth for the active phase
        '''

        checkPrintV = False

        SRXstate = copy(self.CAdomain.currentStates[N_SRX])
        grainstate = copy(self.CAdomain.currentStates[N_GRAIN])

        checktransform = False

        pos_front = where(logical_and(self.pos_phase, self.CAdomain.currentStates[N_SRX] == C_SRX_FRONT))

        countF = len(pos_front[0])

        if countF > 0:
            print("growing")

        for ii in range(countF):
            i = pos_front[0][ii]
            j = pos_front[1][ii]

            if self.CAdomain.currentStates[N_SRX][i][j] == C_SRX_FRONT:  # nuclei front
                neighborhood = calculateMooreNeighborhood_NPBC(self.CAdomain.cellshape, [i, j])

                M = self.phase_mobility
                # P = self.CAdomain.currentStates[N_CELL_ENERGY][i][j]
                P = self.CAdomain.currentStates[N_STRAIN_ENERGY][i][j]
                Lc = self.Lc
                delta_t = self.currentTimestep
                cScale = self.CAConfig.SRX_C1
                step_f = cScale * stepTranformFraction(self.CAdomain.currentStates[N_SRX], neighborhood, M, P, Lc,
                                                       delta_t)

                #########################################################################################################
                if step_f > 0:
                    if not checkPrintV:
                        print("SRX growing rate: ", M * P, "step fraction: ", step_f, "mobility: ", self.phase_mobility,
                              "driving force: ", P)
                        checkPrintV = True
                #########################################################################################################

                total_f = self.CAdomain.currentStates[N_SRX_FRACTION][i][j] + step_f

                if total_f >= 0.999:
                    checktransform = True

                    # debug
                    # print "find one cell been recystallized."

                    # perform transformation
                    self.CAdomain.currentStates[N_SRX_FRACTION][i][j] = 1.0
                    SRXstate[i][j] = 2
                    # front
                    for cell in neighborhood:
                        if not (cell[0] == C_NEIGHBORHOOD_SKIP or cell[1] == C_NEIGHBORHOOD_SKIP):
                            if SRXstate[cell[0]][cell[1]] == 0 and self.CAdomain.currentStates[N_PHASE][cell[0]][
                                cell[1]] == phase:
                                SRXstate[cell[0]][cell[1]] = 1

                    # decide which grain to be transformed
                    grain_new = self.findSRXswitchingGrain(neighborhood)
                    grainstate[i][j] = grain_new

                    # dislocation and cell energy
                    self.CAdomain.currentStates[N_STRAIN_ENERGY][i][j] = 0
                    self.CAdomain.currentStates[N_CELL_ENERGY][i][j] = 0

                    # update GB
                    updateCellGB([i, j], neighborhood[:4], self.CAdomain.currentStates[N_PHASE], grainstate,
                                 self.CAdomain.currentStates[N_PT_GB], 1)

                    if self.CAConfig.SRX_enableGBE and False:
                        grain_old = self.CAdomain.currentStates[N_GB_ENERGY][i][j]
                        count = 0
                        for cell in neighborhood[:4]:
                            if not (cell[0] == C_NEIGHBORHOOD_SKIP or cell[1] == C_NEIGHBORHOOD_SKIP):
                                if self.CAdomain.currentStates[N_GRAIN][cell[0]][cell[1]] != grain_new:
                                    count += 1
                                    if self.CAdomain.currentStates[N_GRAIN][cell[0]][cell[1]] == grain_old:
                                        self.CAdomain.currentStates[N_GB_ENERGY][cell[0]][cell[1]] += self.unitGBE
                                        self.CAdomain.currentStates[N_CELL_ENERGY][cell[0]][cell[1]] += self.unitGBE
                                else:
                                    self.CAdomain.currentStates[N_GB_ENERGY][cell[0]][cell[1]] -= self.unitGBE
                                    self.CAdomain.currentStates[N_CELL_ENERGY][cell[0]][cell[1]] -= self.unitGBE

                        self.CAdomain.currentStates[N_GB_ENERGY][i][j] = count * self.unitGBE
                        self.CAdomain.currentStates[N_CELL_ENERGY][i][j] = count * self.unitGBE

                else:
                    self.CAdomain.currentStates[N_SRX_FRACTION][i][j] = total_f

        if checktransform:
            self.CAdomain.currentStates[N_SRX] = SRXstate
            self.CAdomain.currentStates[N_GRAIN] = grainstate

    def recovery(self):
        currentG = self.CAConfig.get_shear_modulus_kelvin_T(self.current_T)

        updateE = (sqrt(self.E00) - self.CAConfig.SRV_C1 * C_k * self.current_T * log(1 + self.current_t) / sqrt(
            currentG)) ** 2
        poss0 = updateE < 0
        updateE[poss0] = 0

        self.CAdomain.currentStates[N_STRAIN_ENERGY] = updateE

        poss1 = self.CAdomain.currentStates[N_CELL_ENERGY] > 0
        updateE0 = updateE[poss1]

        self.CAdomain.currentStates[N_CELL_ENERGY][poss1] = updateE0

        print("recovery: ", self.CAConfig.SRV_C1 * C_k * self.current_T * log(1 + self.current_t) / sqrt(currentG))

    #         if C_SRX_GB_CHECK:
    #             self.CAdomain.currentStates[N_CELL_ENERGY][poss1] += self.CAdomain.currentStates[N_GB_ENERGY][poss1]

    def recovery2(self):
        # t0 = self.CAConfig.SRV_t0
        t0 = self.CAConfig.get_recovery_t0(self.current_T)

        updateE = self.E00 * exp(-self.current_t / t0)
        pos = self.CAdomain.currentStates[N_CELL_ENERGY] > 0
        self.CAdomain.currentStates[N_CELL_ENERGY][pos] = updateE[pos]
        self.CAdomain.currentStates[N_STRAIN_ENERGY] = updateE

        print("recovering, coeff: ", exp(-self.current_t / t0), "t0: ", t0)

    def coarseningF(self, phase):
        '''
        #1 loop all recrystallized GB cell find 2r neighborhood
        #2 check if all neighborhood cell is recrystallized
        #3 calculate neighborhood grains count
        #4 calcualte curvature
        '''
        copyGrain = False
        mGrainstate = None

        checkPrint = False

        self.updateSRXCurvature()

        # locate cells on RX GB
        coarseningCoef = coarseninCoefficient2(
            self.CAConfig.SRX_C2,
            self.CAConfig.boundary_energy,
            self.phase_mobility,
        )

        poss = where(self.pos_SRX_GB)

        if len(poss[0]) > 0: print("coarsening...", len(poss[0]))

        for ii in range(len(poss[0])):

            i = poss[0][ii]
            j = poss[1][ii]

            cphase = self.CAdomain.currentStates[N_PHASE][i][j]
            SRXstate = self.CAdomain.currentStates[N_SRX][i][j]

            if cphase == phase and SRXstate == C_RECRYSTALLIZED:
                neighborhood2r = array(calculateNthNeighborhoodNumpy_NPBC(self.CAdomain.cellshape, [i, j], 2)).T
                poss0 = sum(neighborhood2r != C_NEIGHBORHOOD_SKIP, 1) == 2
                effNeighborhood = neighborhood2r[poss0]
                poss1 = (effNeighborhood.T[0], effNeighborhood.T[1])

                possPhase = self.CAdomain.currentStates[N_PHASE][poss1] == phase
                phaseNeighborhood = effNeighborhood[possPhase]

                if any(phaseNeighborhood):

                    poss2 = (phaseNeighborhood.T[0], phaseNeighborhood.T[1])
                    possDeformed = self.CAdomain.currentStates[N_SRX][poss2] == C_SRX_FRONT

                    if not any(possDeformed):
                        m_k = self.CAdomain.currentStates[N_CEM_CURVATURE][i][j]

                        grains = self.CAdomain.currentStates[N_GRAIN][poss2]
                        cgrain = self.CAdomain.currentStates[N_GRAIN][i][j]

                        uniqueG, countG = unique(grains, return_counts=True)
                        count_array = array([uniqueG, countG]).T
                        count_array = count_array[argsort(-count_array[:, 1])]

                        if m_k > 0:
                            if self.CAConfig.SRX_pinning > 0 and self.pos_pinning[i][j]:
                                coeff_pinning = self.CAConfig.SRX_pinning
                            else:
                                coeff_pinning = 1.0
                            stepf = coeff_pinning * 1.0e6 * C_MOLE_VOLUME_FERRITE * coarseningCoef * m_k * self.currentTimestep / self.Lc
                            totalf = self.CAdomain.currentStates[N_COARSENING_FRACTION][i][j] + stepf

                            if not checkPrint:
                                print(
                                    "#############################SRX coarsening fraction####################################: ",
                                    stepf)
                                checkPrint = True

                            if totalf >= 0.999:

                                if not copyGrain:
                                    mGrainstate = copy(self.CAdomain.currentStates[N_GRAIN])
                                    copyGrain = True

                                self.CAdomain.currentStates[N_COARSENING_FRACTION][i][j] = 1.0
                                mGrainstate[i][j] = count_array[0][0]

                                # update GB
                                # update GB
                                neighborhood = calculateMooreNeighborhood_NPBC(self.CAdomain.cellshape, [i, j])
                                updateCellGB([i, j], neighborhood[:4], self.CAdomain.currentStates[N_PHASE],
                                             mGrainstate, self.CAdomain.currentStates[N_PT_GB], 1)

                                if self.CAConfig.SRX_enableGBE and False:

                                    # update energy

                                    for cell in neighborhood[:4]:
                                        if not (cell[0] == C_NEIGHBORHOOD_SKIP or cell[1] == C_NEIGHBORHOOD_SKIP):
                                            if self.CAdomain.currentStates[N_GRAIN][cell[0]][cell[1]] == cgrain:
                                                self.CAdomain.currentStates[N_GB_ENERGY][cell[0]][
                                                    cell[1]] += self.unitGBE
                                                self.CAdomain.currentStates[N_CELL_ENERGY][cell[0]][
                                                    cell[1]] += self.unitGBE

                                                self.CAdomain.currentStates[N_GB_ENERGY][i][j] += self.unitGBE
                                                self.CAdomain.currentStates[N_CELL_ENERGY][i][j] += self.unitGBE
                                            elif self.CAdomain.currentStates[N_GRAIN][cell[0]][cell[1]] == \
                                                    count_array[0][0]:
                                                self.CAdomain.currentStates[N_GB_ENERGY][cell[0]][
                                                    cell[1]] -= self.unitGBE
                                                self.CAdomain.currentStates[N_CELL_ENERGY][cell[0]][
                                                    cell[1]] -= self.unitGBE

                                                self.CAdomain.currentStates[N_GB_ENERGY][i][j] -= self.unitGBE
                                                self.CAdomain.currentStates[N_CELL_ENERGY][i][j] -= self.unitGBE

                            else:
                                self.CAdomain.currentStates[N_COARSENING_FRACTION][i][j] = totalf

        if copyGrain:
            self.CAdomain.currentStates[N_GRAIN] = mGrainstate

            # update GB
            # debug
            # print "coarsening happened."

    def write_ini_file(self, file):
        self.CAdomain.CAData.laststepstates = self.CAdomain.currentStates
        self.CAdomain.CAData.writeToFile(file)

        self.resultfile = file

    def get_result_file(self):
        result_filename = f"{self.projectName}.mesdb"
        return str(self.outputDir / result_filename)

    def run(self):
        phase = self.CAConfig.enabledPhase
        self.outputDir.mkdir(parents=True, exist_ok=True)
        file = self.get_result_file()
        STEP = 0
        checkEnd = False
        self.current_t = 0
        self.current_T = None

        self.precalculation(phase)

        # update initial ca file
        ##erase original ca file
        self.write_ini_file(file)

        # config file
        self.CAConfig.writeConfigFile(file)
        self.initialize_step_time_file()

        self.lastSaveStep = 0
        self.lastSaveStep_T = self.Ts
        self.lastSaveStep_t = self.current_t

        while 1:
            # 1 get calculation time step
            print("current STEP: ", STEP)

            current_T = self.getCurrentTemperature(self.current_t)

            if current_T != self.current_T:
                # update material data
                self.updateMaterialData(current_T)
                self.current_T = current_T

                self.checkUpdateTimestep = True
            else:
                self.checkUpdateTimestep = False

            if STEP == 0:
                self.getAdaptiveTimestep()

            # nucleation
            self.Nucleation(phase)

            # growth
            self.grow_F(phase)

            # coarsening
            if STEP % self.CAConfig.SRX_coarsening_frequency == 0:
                self.coarseningF(phase)

            # recovery
            if self.CAConfig.SRV_mode == 2:
                self.recovery2()
            elif self.CAConfig.SRV_mode == 1:
                self.recovery()

            if self.checkUpdateTimestep:
                self.getAdaptiveTimestep()

            if self.current_t >= self.totalTime:
                checkEnd = True
                STEP = 0
                print("calculation ended!")

            self.current_t += self.currentTimestep
            result_saved = self.updateResultFile(STEP, self.current_t, self.current_T)
            if result_saved:
                current_srx_fraction = self.calculate_total_srx_fraction()
                if current_srx_fraction >= self.CAConfig.stopSRXFraction:
                    checkEnd = True
                    print(
                        "target SRX fraction reached:",
                        current_srx_fraction,
                        ">=",
                        self.CAConfig.stopSRXFraction,
                    )
                if self.lastSaveStep >= self.CAConfig.maxOutputSteps:
                    checkEnd = True
                    print("maximum output steps reached:", self.CAConfig.maxOutputSteps)
            STEP += 1

            if checkEnd: break


if __name__ == "__main__":
    config_file = os.path.join("configs", "calculation.json")
    ca_file = os.path.join("test", "CA_WP_1.dat")
    output_dir = os.path.join("test")

    solver = SRX_SOLVER(config_file, ca_file, output_dir)

    solver.run()






