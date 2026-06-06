# -*- coding: utf-8 -*-
'''
Created on 2016年9月29日

predefined state name and value constants
@author: JackShen
'''

from numpy import *

ISOTROPIC_SWITCHING_PROBABILITY = array([0.8, 0.25])
LENGTH_FACTOR = [1.0, sqrt(2.0)]

# name constants
N_PHASE = "N_PHASE"  # phase state
N_SRX = "N_SRX"  # SRX state
N_GRAIN = "N_GRAIN"  # orientation
N_SRX_FRACTION = "N_SRX_FRACTION"  # SRX fraction
N_PT_FRACTION = "N_PT_FRACTION"  # PT fraction
N_RO_DENSITY = "N_RO_DENSITY"  # dislocation density
N_PT_GB = "N_PT_GB"  # grain boundary, 0: GB_NO, 2: 2 grain GB,...
N_PT_FRONT = "N_PT_FRONT"

N_GB_ENERGY = "N_GB_ENERGY"
N_CELL_ENERGY = "N_CELL_ENERGY"
N_PROBABILITY = "N_PROBABILITY"
N_PROBABILITY_PT = "N_PROBABILITY_PT"
N_PROBABILITY_SRX = "N_PROBABILITY_SRX"
N_COARSENING_FRACTION = "N_COARSENING_FRACTION"

N_CONCENTRATION_CARBON = "N_CONCENTRATION_CARBON"
N_CONCENTRATION_CARBON2 = "N_CONCENTRATION_CARBON2"
N_DCOEFF_CARBON = "N_DCOEFF_CARBON"
N_MAX_CARBON = "N_MAX_CARBON"

N_PRIORITY_SITES = "N_PRIORITY_SITES"
N_CEM_SPHERIZING = "N_CEM_SPHERIZING"
N_CEM_SPHERIZING_FRACTION = "N_CEM_SPHERIZING_FRACTION"
N_CEM_ADDING_FRACTION = "N_CEM_ADDING_FRACTION"

N_CEM_FRACTION = "N_CEM_FRACTION"

N_STRAIN_ENERGY = "N_STRAIN_ENERGY"

N_TEST = "N_TEST"

N_PIXEL_COLOR_GREY = "N_PIXEL_COLOR_GREY"

N_CEM_CURVATURE = "N_CEM_CURVATURE"
N_CEM_SPHERE_CHECK = "N_CEM_SPHERE_CHECK"
N_CURVATURE_CHECK = "N_CURVATURE_CHECK"

N_SPHERE_TARGET = "N_SPHERE_TARGET"

########EBSD
N_ORIENTATION = "N_ORIENTATION"
N_ORIENTATION_EULER1 = "N_ORIENTATION_EULER1"
N_ORIENTATION_EULER2 = "N_ORIENTATION_EULER2"
N_ORIENTATION_EULER3 = "N_ORIENTATION_EULER3"

N_ORIENTATION_BC = "N_ORIENTATION_BC"

N_EBSD_PHASE = "N_EBSD_PHASE"

N_EBSD_EDS_1 = "N_EBSD_EDS_1"

N_BINARIZATION = "N_BINARIZATION"

N_HIGHLIGHTS = "N_HIGHLIGHTS"

C_EBSD_SEARCHING = 0.2
C_EBSD_ERROR = 1

NAMEPHASES = ["NONE", "AUSTENITE", "FERRITE", "PEARLITE", "BAINITE", "MARTENSITE", "CEMENTITE", "", "", "MX"]
NAMESTATES = [N_PHASE, N_SRX, N_GRAIN, N_SRX_FRACTION, N_PT_FRACTION, N_RO_DENSITY, N_PT_GB, "OTHER",
              N_GB_ENERGY, N_CELL_ENERGY, N_PROBABILITY, N_COARSENING_FRACTION, N_PROBABILITY_PT,
              N_PROBABILITY_SRX, N_CONCENTRATION_CARBON, N_PT_FRONT, N_DCOEFF_CARBON, N_MAX_CARBON,
              N_TEST, N_PRIORITY_SITES, N_PIXEL_COLOR_GREY, N_CEM_SPHERIZING, N_CEM_SPHERIZING_FRACTION,
              N_CEM_ADDING_FRACTION, N_STRAIN_ENERGY, N_CONCENTRATION_CARBON2, N_CEM_FRACTION, N_CEM_CURVATURE,
              N_CEM_SPHERE_CHECK, N_CURVATURE_CHECK, N_SPHERE_TARGET, N_ORIENTATION, N_ORIENTATION_EULER1,
              N_ORIENTATION_EULER2, N_ORIENTATION_EULER3, N_ORIENTATION_BC, N_EBSD_PHASE, N_BINARIZATION,
              N_HIGHLIGHTS, N_EBSD_EDS_1]

SAVESTATES = [N_PHASE, N_GRAIN, N_PT_GB, N_CONCENTRATION_CARBON, N_CEM_SPHERIZING_FRACTION,
              N_CONCENTRATION_CARBON2, N_CEM_FRACTION, N_CEM_CURVATURE]

TYPESTATES = ["INT", "INT", "INT", "FLOAT", "FLOAT", "FLOAT", "INT", "FLOAT", "FLOAT", "FLOAT",
              "FLOAT", "FLOAT", "FLOAT", "FLOAT", "FLOAT", "INT", "FLOAT", "FLOAT", "FLOAT", "INT",
              "FLOAT", "INT", "FLOAT", "FLOAT", "FLOAT", "FLOAT", "FLOAT", "FLOAT", "INT", "INT", "INT",
              "FLOAT", "FLOAT", "FLOAT", "FLOAT", "FLOAT", "INT", "INT", "INT", "FLOAT"]

COLOR_1 = [N_SRX_FRACTION, N_PT_FRACTION, N_RO_DENSITY, "OTHER", N_GB_ENERGY, N_CELL_ENERGY,
           N_PROBABILITY, N_COARSENING_FRACTION, N_PROBABILITY_PT, N_PROBABILITY_SRX,
           N_CONCENTRATION_CARBON, N_PT_FRONT, N_GRAIN, N_DCOEFF_CARBON, N_MAX_CARBON, N_PIXEL_COLOR_GREY,
           N_STRAIN_ENERGY]

# value constants
##phases
C_DEFORMED = 0
C_SRX_FRONT = 1  # defined for CA transition algorithm/transformation front
C_RECRYSTALLIZED = 2

C_PT_NONE = 0
C_PT_AUSTENITE = 1
C_PT_FERRITE = 2
C_PT_PEARLITE = 3
C_PT_BAINITE = 4
C_PT_MARTENSITE = 5
C_PT_CEMENTITE = 6
C_PT_NUCLEI_1 = 7
C_PT_NUCLEI_2 = 8
# C_PT_FRONT = -1                            #defined for CA transition algorithm
C_PT_FRONT = 9
C_PT_CEM_NONE = 4

C_PT_NONE2 = 10

C_PT_NUCLEI_A_P = 11
C_PT_NUCLEI_A_F = 12

##GB
C_PT_GB_YES = 1
C_PT_GB_NO = 0
C_PT_GB_JOINT = 2

C_PRIORITY_YES = 1
C_PRIORITY_No = 0

C_CURVATURE_YES = 1
C_CURVATURE_NO = 0

C_TARGET_YES = 1
C_TARGET_NO = 0

C_CURVATURE_CRITICLE = 30

C_PT_GB_FAKE = 22

# UINT
C_LENGTH_UM = 0

C_NEIGHBORHOOD_SKIP = -1
C_GB_REFINEMENT = 2

# LOG
C_LOG_DEBUG = 10
C_LOG_INFO = 20
C_LOG_WARNING = 30
C_LOG_ERROR = 40
C_LOG_CRITICLE = 50

############################
##calculation constants
C_k = 1.38064852e-23  # UNIT:m2 kg s-2 K-1
C_R = 8.3144598  # UNIT:J mol−1 K−1
C_CURVATURE_A = 1.28

C_MOLE_VOLUME_THETA = 5.84
C_MOLE_VOLUME_GAMA = 10.543e-6
C_VOLUME_MOLE_GAMA = 1.4e5
C_MOLE_VOLUME_FERRITE = 10.543e-6

# fake_diffusion_alfa = 10.0
# fake_diffusion_gama = 100.0
# fake_diffusion_GB = 10.0

fake_diffusion_alfa = 1.0
fake_diffusion_gama = 1.0
fake_diffusion_GB = 10.0

fake_coarsening = 1.0e12

Q_gama = 141500.0  # c.halder 2014
Q_srx = 1.7e5

C_KELVEN_ZERO = 273.0
C_Q_A_F = 140000.0  # c.bos

C_k_growth = 0.2
C_k_SRX = 0.2

C_CEM_RESOLUTION = 5
C_CEM_RESOLUTION2 = 35
C_POLY_RESOLUTION = 10.0
C_CONCENTRATION_GB_k = 1.0
C_A_F_k1 = 1.0e-2  # deltaG---alfa - gama around cem            1.0e-2 for lamellar structure, 5.0e-1 for sphere
C_A_F_k2 = 1.0e-1  # coeff deltaG--high carbon alfa-gama
C_MOBILITY_SCALE_GB = 3.0
C_MOBILITY_SCALE_CEM = 1.0
C_DIFFUSION_SCALE = 5.0e3

C_MOBILITY_A_F0 = 5.0e-1
C_MOBILITY_A_Cem0 = 5.0e-2  # 5.0e-2 for lamellar, 1.0e-3 for sphere
C_MOBILITY_F_Cem0 = 5.0e-1

C_MOBILITY_COEFF = 1.0e-2

C_CEM_SEEDING_COEFF = 1.0e-1

C_SMALL_VALUE = 1.0e-5
C_SMALL_VALUE_A = 5.0e-3
C_SMALL_VALUE_F = 1.0e-3

C_GBE_k = 1.0
C_SRX_GB_CHECK = 0

C_KINK_2 = 14
C_KINK_3 = 8

C_KINK_CEM = 14.5
# C_CEM_CRITICLE_GAMA = 13
C_KINK_CEM_CRITICLE = 15
C_SPHERIZE_CRITICLE = 25

C_SRX_C1 = 5.7e18

# SRX nucleation adjustment
C_SRX_CRITICLE = 0.7
C_SRX_NUCLEATION_1 = 2.0
C_SRX_NUCLEATION_2 = 1.0

C_SRX_NUCLEATION_SMALL = 1.0e-6

C_DISSOLUTION_SCALE = 5.0

C_GB_THICKNESS = 1
C_WITH_GB = 1
C_WITH_CARBON_GAMA_ALFA = 1
C_CEM_SITES = 1

C_PRIORITY_PORTION = 0.025
C_LAMELLAR_FIX_COEFF = -0.04  # 0.08

C_CALCULATE_SPHERIZING = 1

C_CARBON_CEM = 6.67
C_CARBON_FER = 0.01

############################
##CPFEM

##material composition
ELEMENT_ITEM = ["FE", "C", "MN", "CR", "CO", "CU", "MO", "NB", "NI", "O", "SI", "TA", "TI", "V", "W", "B", "AL", "N",
                "P", "S"]
ELEMENT_M = [56.0, 0.0, 52.0, 64.0, 0.0, 55.0, 0.0, 0.0, 59.0, 0.0, 28.0, 0.0, 0.0, 0.0, 0.0, 0.0, 12.0, 0.0, 0.0, 0.0]
##material properties
PROPERTY_ITEM = ["MODULUS", "SHEAR_MODULUS", "B_VECTOR", "GBE_M", "Q_RX", "D0", "D_GB", "D_C"]
PDIAGRAM_ITEM = ["RT", "C_alfa_RT", "A1", "C_alfa_A1", "C_gama_A1", "Acm_max", "A3_max", "C_gama_max"]

##pt
C_NUCLEI_A_START = 1000
C_NUCLEI_F_START = 2000
C_NUCLEI_P_START = 3000
C_NUCLEI_M_START = 5000
C_NUCLEI_C_START = 6000

C_SRX_A_START = 7000
C_SRX_F_START = 8000

C_PT_NUCLEI_FRONT_F = 2
C_PT_NUCLEI_FRONT_ELSE = 1

C_PT_PHASE_F = 3
C_PT_PHASE_ELSE = 4

C_TYPE_PT = 1
C_TYPE_RX = 2

# 2nd position
POS_INNER = 0
POS_GB = 1
POS_JOINT_TWO = 2
POS_JOINT_THREE = 3

C_GB_VIEW = -100

# general color
C_GB_COLOR = [0, 0, 0]  # black
C_COLOR_BLACK = [0, 0, 0]
C_COLOR_WHITE = [1, 1, 1]
C_COLOR_RED = [1, 0, 0]
C_COLOR_SCHEME_RAINBOW = 0
C_COLOR_SCHEME_GRAYSCALE = 1
C_COLOR_SCHEME_BACKGROUND = 1
C_COLOR_SCHEME_RADIATION = 2
C_COLOR_SCHEME_COOL_WARM = 3
C_COLOR_SCHEME_WARM = 4

C_COLOR_UNDER = [1.0, 1.0, 1.0]
C_COLOR_OVER = [1.0, 1.0, 1.0]

C_COLOR_HIGHLIGHT = [[1.0, 1.0, 1.0, 0.3], [1.0, 1.0, 0, 0.8]]

C_RAINBOW = [[0, 0, 0, 1.0], [0.5, 0, 1.0, 0], [1.0, 1.0, 0, 0]]  # blue-green-red
C_GRAYSCALE = [[0, 0, 0, 0], [0.5, 0.498, 0.498, 0.498], [1.0, 1.0, 1.0, 1.0]]  # black-gray-white
C_RADIATION = [[0, 0, 0, 0], [0.4, 1.0, 0, 0], [0.75, 1.0, 1.0, 0], [1.0, 1.0, 1.0, 1.0]]  # black-red-yellow-white
C_COLDWARM = [[0, 0.231, 0.298, 0.753], [0.5, 0.867, 0.867, 0.867], [1.0, 0.706, 0.016, 0.149]]  # blue-red
C_WARM = [[0, 0.698, 0.133, 0.133], [0.3, 0.8902, 0.4117, 0.0196], [0.74, 0.9333, 0.8235, 0.00784],
          [1.0, 1.0, 1.0, 0.00784]]  #

COLOR_SET = [C_RAINBOW, C_GRAYSCALE, C_RADIATION, C_COLDWARM, C_WARM]

C_COLOR_PORBELINE = [0, 0, 0]
C_COLOR_POLYLINE = [255, 0, 0]
C_PROBE_PLOT_POINTS = 30
C_PROBE_PLOT_MARGIN = 1.0e-3

C_TYPE_LAMELLAR = 1
C_TYPE_SPHERE = 2
C_TYPE_MIXED = 3

C_BACKGROUND_TRANSPARENCY = 0.5

C_SCALEBAR_RANGE = ["0.01", "0.1", "0.2", "0.5", "1", "5", "10", "20", "50", "100"]

# CPFEM DAMASK phase items
DAMASK_phase_phenopowerlaw_items = ["elasticity", "plasticity", "lattice_structure", "Nslip", "Ntwin", "c11", "c12",
                                    "c44", "gdot0_slip", "n_slip",
                                    "tau0_slip", "tausat_slip", "gdot0_twin", "n_twin", "tau0_twin", "s_pr", "twin_b",
                                    "twin_c", "twin_d", "twin_e",
                                    "h0_slipslip", "h0_twinslip", "h0_twintwin", "interaction_slipslip",
                                    "interaction_sliptwin", "interaction_twinslip",
                                    "interaction_twintwin", "w0_slip", "atol_resistance"]

DAMASK_phase_phenopowerlaw_values = ["hooke", "phenopowerlaw", "bcc", "12", "0", "0.0", "0.0", "0.0", "0.001", "20",
                                     "0.0", "0.0", "0.001", "20", "0.0",
                                     "0", "0", "0", "0", "0", "0.0", "0", "0", "1 1 1.4 1.4 1.4 1.4", "1 " * 16,
                                     "1 " * 16, "1 " * 20, "2.0", "1"]

DAMASK_homo_items = ["type", "Ngrains"]

##heating definition
C_HEATING_ISOCHRONAL = 1
C_HEATING_ISOTHERMAL = 2
C_HEATING_MIXED = 3

##adaptive time and temperature step
MAX_TEMPERATURE_STEP = 10.0

C_CEM_SPHERIZING_YES = 1
C_CEM_SPHERIZING_NO = 0

C_CEM_NONE = 0
C_CEM_TRANSFORMED = 2
C_CEM_FRONT = 1

C_CEM_SPHERERATE_MIN = 25
C_CEM_BOUNDARY_ENERGY = 0.5
C_CEM_SPHERERATE_COEFF = 1.0e-2

##file saving frequency
C_SAVE_STEP_FREQUENCY = 10
C_SAVE_LOWTEMP_FREQUENCY = 50.0
C_SAVE_HIGHTEMP_FREQUENCY = 5.0
C_SAVE_TIME_FREQUENCY = 1.0

C_CEM_SPHERE_FREQUENCY = 10

C_SHEAR_MODULI_GAMA_RT = 8.0e10
C_SHEAR_MODULI_ALFA_RT = 8.0e10

C_DIFFUSION_SCALE_GAMA = 1.0

C_SRX_MOBILITY_COEFF = 1.5e-3
C_SRX_SAVE_STEP_MAX = 200

C_VT_TYPE_RANDOM = 0
C_VT_TYPE_HOMO = 1

C_VON_NEWMANN = 8

C_CEM_CRITICLE = 0.3
C_CEM_DISSOLUTION_SCALE = 0.8

######################Diffusion ITEMS###############################
C_DIFFUSION_ALFA = 0
C_DIFFUSION_GAMA = 1
######################GROWTH ITEMS##################################
C_GROWTH_ALFA_GAMA = 0

C_GRAIN_CEM_NONE = -1

CEM_RESOLUTION_1D = 50.0

C_SAVE_1D_AS_2D = False

C_SPHERIZE_CRITICLE_RATIO = 0.9

C1 = array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
C2 = array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
C3 = array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]])

C4 = array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]])
C5 = array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]])
C6 = array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])

C7 = array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
C8 = array([[0, 1, 0], [1, 0, 0, ], [0, 0, -1]])
C9 = array([[-1, 0, 0], [0, 0, -1], [0, -1, 0]])

C10 = array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]])
C11 = array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
C12 = array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])

C13 = array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
C14 = array([[0, 1, 0], [0, 0, -1], [-1, 0, 0]])
C15 = array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]])

C16 = array([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
C17 = array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
C18 = array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])

C19 = array([[0, 0, -1], [1, 0, 0], [0, -1, 0]])
C20 = array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])
C21 = array([[0, 0, -1], [0, -1, 0], [-1, 0, 0]])

C22 = array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])
C23 = array([[0, 0, 1], [0, -1, 0], [1, 0, 0]])
C24 = array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])

C = [C1, C2, C3, C4, C5, C6, C7, C8, C9, C10, C11, C12, C13, C14, C15, C16, C17, C18, C19, C20, C21, C22, C23, C24]


