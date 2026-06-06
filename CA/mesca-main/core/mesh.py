# -*- coding: utf-8 -*-
'''
Created on 2016年7月15日

read mesh data and converted to occ shape

@author: JackShen
'''
import sys
import os
from numpy import *

try:
    from .general_functions import *
except ImportError:
    from general_functions import *

faces = [[0,3,2,1],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7],[4,5,6,7]]

class cNode():
    def __init__(self, index, coord):
        
        self.index = int(index)
        self.coord = [float(each) for each in coord]
        
class cElement():
    def __init__(self, index, nodelist):
        self.index = int(index)
        self.nodelist = nodelist              #list of cnode

class build_FE2D_mesh():
    def __init__(self, domainshape = None):
        
        self.nodes = []
        self.elements = []
        self.elementsList = []       #[index, point1,...]
        self.nodesList = []
        
        self.numpy_nodes = None
        self.numpy_elements = None
        self.numpy_nodeindex = None
        self.numpy_elementindex = None
        
        self.domainshape = domainshape
        
    def findNodeByIndex(self,index):
#         for each in self.nodes:
#             if each[0] == index:
#                 node = cNode(index, each[1:])
#                 return node
#             
#         return -1
        for each in self.nodesList:
            if each.index == index:
                return each
        return -1
    
    def read_datablock(self, datablock, scale = 1.0):
        
        if datablock:
            
            #parsing data
            #lines = datablock.split("\n")
            lines = datablock
            for index, line in enumerate(lines):
                if line[:-1] == "*NODE":
                    nodeindex_start = index+1
                    
                if line[:-1] == "*NODE END":
                    nodeindex_end = index-1
                    
                if line[:-1] == "*ELEMENT":
                    elementindex_start = index+1
                
                if line[:-1] == "*ELEMENT END":
                    elementindex_end = index-1 
                    
            for line in lines[nodeindex_start:nodeindex_end+1]:
                items = line[:-1].split()
                if len(items) == 3:
                    self.nodes.append(items)
                    
            for line in lines[elementindex_start:elementindex_end+1]:
                items = line[:-1].split()
                if len(items) == 5:
                    self.elements.append(items)
            
            self.convert_to_numpy(scale)
            
          
        
    def readfile(self, filepath):
        
        self.filepath = filepath
        
        if os.path.isfile(self.filepath):
            fp = open(self.filepath, "r").read()
            
            #parsing data
            lines = fp.split("\n")
            for index, line in enumerate(lines):
                if line == "*NODE":
                    nodeindex_start = index+1
                    
                if line == "*NODE END":
                    nodeindex_end = index-1
                    
                if line == "*ELEMENT":
                    elementindex_start = index+1
                
                if line == "*ELEMENT END":
                    elementindex_end = index-1 
                    
            for line in lines[nodeindex_start:nodeindex_end+1]:
                items = line.split()
                if len(items) == 3:
                    self.nodes.append(items)
                    
            for line in lines[elementindex_start:elementindex_end+1]:
                items = line.split()
                if len(items) == 5:
                    self.elements.append(items)
            
            self.convert_to_numpy()
            
    def convert_to_numpy(self, scale = 1.0):
        #nodes
        nodeCount = len(self.nodes)
        self.numpy_nodeindex = zeros(nodeCount, dtype = int32)
        self.numpy_nodes = zeros((nodeCount,2), dtype = float32)
        
        for index, item in enumerate(self.nodes):
            self.numpy_nodeindex[index] = int(item[0])
            self.numpy_nodes[index] = [float(i)*scale for i in item[1:]]
            
        #elements
        elementCount = len(self.elements)
        self.numpy_elementindex = zeros(elementCount, dtype = int32)
        self.numpy_elements = zeros((elementCount,4), dtype = int32)
        
        for index, item in enumerate(self.elements):
            self.numpy_elementindex[index] = int(item[0])
            self.numpy_elements[index] = [int(i) for i in item[1:]]
            
    def calcultemindistance(self):
        self.minDistance = min_dist(self.numpy_nodes)
            
    def calculate_element_centroid(self):
        #centroid position (sum(x)/4, sum(y)/4)
        
        self.numpy_elementcentroids = zeros((len(self.elements),2), dtype = float32)
        
        index = 0
        for element in self.numpy_elements:
            point1 = self.numpy_nodes[self.numpy_nodeindex == element[0]]
            point2 = self.numpy_nodes[self.numpy_nodeindex == element[1]]
            point3 = self.numpy_nodes[self.numpy_nodeindex == element[2]]
            point4 = self.numpy_nodes[self.numpy_nodeindex == element[3]]
            
            centroid = (point1+point2+point3+point4)/4
            self.numpy_elementcentroids[index] = centroid[0]
            index+=1
            
    def calculate_element_centroid2(self):
        #centroid position (sum(x)/4, sum(y)/4)
        print("calculating deformed element centroid...")
        
        if self.domainshape is not None:
            print("vectorizing...")
            elementcentroids = zeros((self.domainshape[0],self.domainshape[1],2), dtype = float32)
            nodescoord = reshape(self.numpy_nodes, (self.domainshape[0]+1,self.domainshape[1]+1,2))
            
            nodes1 = nodescoord[:-1, :-1, :]
            nodes2 = nodescoord[:-1, 1:, :]
            nodes3 = nodescoord[1:, 1:, :]
            nodes4 = nodescoord[1:, :-1, :]
            
            elementcentroids = (nodes1+nodes2+nodes3+nodes4)/4.0
            
            self.numpy_elementcentroids = reshape(elementcentroids, (-1,2))
        else:
            
            print("looping...")
            self.numpy_elementcentroids = zeros((len(self.elements),2), dtype = float32)
            
            index = 0
            for element in self.numpy_elements:
                point1 = self.numpy_nodes[self.numpy_nodeindex == element[0]]
                point2 = self.numpy_nodes[self.numpy_nodeindex == element[1]]
                point3 = self.numpy_nodes[self.numpy_nodeindex == element[2]]
                point4 = self.numpy_nodes[self.numpy_nodeindex == element[3]]
                
                centroid = (point1+point2+point3+point4)/4
                self.numpy_elementcentroids[index] = centroid[0]
                index+=1
            
            
if __name__ == "__main__":
    pass
