"""Lightweight compatibility helpers for the legacy CA solver."""

from __future__ import annotations

import builtins
import math

import numpy as np

from state_constants import *


def linear_interpolation(x, x1, y1, x2, y2):
    if x1 == x2:
        return (y1 + y2) / 2.0
    return y1 + (x - x1) * (y2 - y1) / float(x2 - x1)


def min_dist(points):
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 2:
        return 0.0
    deltas = points[:, None, :] - points[None, :, :]
    distances = np.sqrt(np.sum(deltas * deltas, axis=2))
    distances[distances == 0.0] = np.inf
    return float(np.min(distances))


def _neighborhood_cell(cellshape, i, j):
    if 0 <= i < cellshape[0] and 0 <= j < cellshape[1]:
        return [i, j]
    return [C_NEIGHBORHOOD_SKIP, C_NEIGHBORHOOD_SKIP]


def calculateMooreNeighborhood_NPBC(cellshape, cell):
    i, j = cell
    offsets = [
        (-1, 0),
        (0, -1),
        (0, 1),
        (1, 0),
        (-1, -1),
        (-1, 1),
        (1, -1),
        (1, 1),
    ]
    return [_neighborhood_cell(cellshape, i + di, j + dj) for di, dj in offsets]


def calculate_Moore_neighborhood(cellshape, cell):
    return calculateMooreNeighborhood_NPBC(cellshape, cell)


def calculateNthNeighborhoodNumpy_NPBC(cellshape, cell, radius):
    radius = int(radius)
    i0, j0 = int(cell[0]), int(cell[1])
    rows, cols = int(cellshape[0]), int(cellshape[1])
    neighborhoods = []

    for i in range(i0 - radius, i0 + radius + 1):
        for j in range(j0 - radius, j0 + radius + 1):
            if i == i0 and j == j0:
                continue
            if i < 0 or i >= rows or j < 0 or j >= cols:
                continue
            neighborhoods.append([i, j])

    if not neighborhoods:
        return (np.asarray([], dtype=np.int64), np.asarray([], dtype=np.int64))

    neighborhoods = np.asarray(neighborhoods, dtype=np.int64).T
    return (neighborhoods[0], neighborhoods[1])


def _is_integral_state(name, values):
    if name in {
        N_GRAIN,
        N_PHASE,
        N_PT_GB,
        N_SRX,
        N_ORIENTATION_BC,
        N_EBSD_PHASE,
        N_RO_DENSITY,
    }:
        return True
    if np.issubdtype(values.dtype, np.integer):
        return True
    return np.allclose(values, np.round(values))


def resetStateDatatype(states):
    converted = {}
    for name, values in states.items():
        array_values = np.asarray(values)
        if _is_integral_state(name, array_values):
            converted[name] = array_values.astype(np.int32)
        else:
            converted[name] = array_values.astype(np.float32)
    return converted


def resetStateDatashape(states, domainshape):
    reshaped = {}
    for name, values in states.items():
        reshaped[name] = np.asarray(values).reshape(domainshape)
    return reshaped


def _valid_cells(cells):
    return [
        [int(cell[0]), int(cell[1])]
        for cell in cells
        if cell[0] != C_NEIGHBORHOOD_SKIP and cell[1] != C_NEIGHBORHOOD_SKIP
    ]


def _phase_for_grain(phase_state, grain_state, grain):
    positions = grain_state == grain
    if not np.any(positions):
        raise ValueError(f"Cannot find phase for grain {grain}.")
    return phase_state[positions][0]


def _encode_gb_state(phases):
    return int("".join(str(int(phase)) for phase in sorted(phases)))


def updateCellGB(cell, neighborhood, phase_state, grain_state, gb_state, mode=0):
    """
    Update GB states for one changed cell and its valid von Neumann neighbors.

    This follows the old Python 2.7 implementation in test/general_functions.py:
    a GB state is encoded as the sorted concatenation of the phases belonging
    to the center grain and every adjacent different grain. Existing fake GB
    markers are preserved unless mode is truthy.
    """
    phase_state = np.asarray(phase_state)
    grain_state = np.asarray(grain_state)
    cellshape = phase_state.shape
    update_cells = [[int(cell[0]), int(cell[1])]]
    update_cells.extend(_valid_cells(neighborhood))

    for i, j in update_cells:
        center_grain = grain_state[i, j]
        center_phase = phase_state[i, j]

        local_neighborhood = calculateMooreNeighborhood_NPBC(cellshape, [i, j])[:4]
        effective_neighborhood = np.asarray(_valid_cells(local_neighborhood), dtype=np.int64)

        if effective_neighborhood.size == 0:
            gb_state[i, j] = 0
            continue

        positions = (effective_neighborhood[:, 0], effective_neighborhood[:, 1])
        neighbor_grains = grain_state[positions]

        if np.any(neighbor_grains != center_grain):
            if gb_state[i, j] == C_PT_GB_FAKE and not mode:
                continue

            boundary_grains = np.unique(neighbor_grains[neighbor_grains != center_grain])
            phases = [center_phase]
            for boundary_grain in boundary_grains:
                phases.append(_phase_for_grain(phase_state, grain_state, boundary_grain))

            gb_state[i, j] = _encode_gb_state(phases)
        else:
            gb_state[i, j] = 0


def updateGB_NPBC(domain):
    gb_state = domain.currentStates[N_PT_GB]
    gb_state[:] = 0
    for i in range(domain.icount):
        for j in range(domain.jcount):
            neighborhood = calculateMooreNeighborhood_NPBC(domain.cellshape, [i, j])[:4]
            updateCellGB(
                [i, j],
                neighborhood,
                domain.currentStates[N_PHASE],
                domain.currentStates[N_GRAIN],
                gb_state,
                mode=1,
            )


def reset_grains(domain):
    if N_GRAIN in domain.currentStates:
        domain.currentStates[N_GRAIN] = np.asarray(domain.currentStates[N_GRAIN], dtype=np.int32)


def GB_energy2(rm, Lc):
    """
    Legacy grain-boundary energy conversion.

    Returns the grain-boundary contribution in J/mol, matching the old
    implementation in test/general_functions.py.
    """
    return (0.5 * float(rm) / float(Lc)) * C_GBE_k * C_MOLE_VOLUME_GAMA


def calculateMobility1(scale, coeff, activation_energy, temperature):
    temperature = builtins.max(float(temperature), 1.0)
    return float(scale) * float(coeff) * math.exp(-float(activation_energy) / (C_R * temperature))


def GB_Mobility(scale, diffusion_coeff, burger_vector, temperature, activation_energy):
    temperature = builtins.max(float(temperature), 1.0)
    return (
        float(scale)
        * float(diffusion_coeff)
        * builtins.max(float(burger_vector), 1.0e-12)
        * math.exp(-float(activation_energy) / (C_R * temperature))
    )


def nucleationProbability1(C2, C1, energy, Ec1, Ec2, activation_energy, temperature, cell_length, delta_t):
    energy = np.asarray(energy, dtype=np.float64)
    probabilities = np.zeros_like(energy, dtype=np.float64)

    if Ec1 == Ec2:
        energy_scale = np.where(energy >= Ec1, C1, 0.0)
    else:
        lower = builtins.min(Ec1, Ec2)
        upper = builtins.max(Ec1, Ec2)
        low_coeff = C2 if Ec2 <= Ec1 else C1
        high_coeff = C1 if Ec1 >= Ec2 else C2

        mid = np.logical_and(energy >= lower, energy < upper)
        energy_scale = np.zeros_like(energy, dtype=np.float64)
        energy_scale[energy >= upper] = high_coeff
        energy_scale[mid] = linear_interpolation(energy[mid], lower, low_coeff, upper, high_coeff)

    temperature = builtins.max(float(temperature), 1.0)
    scale = math.exp(-float(activation_energy) / (C_R * temperature))
    timestep_factor = builtins.max(float(delta_t), 0.0) * builtins.max(float(cell_length), 1.0e-12)
    probabilities[:] = energy_scale * scale * timestep_factor
    return np.clip(probabilities, 0.0, 1.0).astype(np.float32)


def stepTranformFraction(srx_state, neighborhood, mobility, driving_force, cell_length, delta_t):
    valid_neighbors = [
        (ni, nj)
        for ni, nj in neighborhood
        if ni != C_NEIGHBORHOOD_SKIP and nj != C_NEIGHBORHOOD_SKIP
    ]
    if not valid_neighbors:
        return 0.0

    rx_neighbors = builtins.sum(
        1
        for ni, nj in valid_neighbors
        if srx_state[ni][nj] in (C_SRX_FRONT, C_RECRYSTALLIZED)
    )
    if rx_neighbors == 0:
        return 0.0

    neighbor_fraction = rx_neighbors / float(len(valid_neighbors))
    scale = builtins.max(float(mobility), 0.0) * builtins.max(float(driving_force), 0.0)
    scale *= builtins.max(float(delta_t), 0.0) / builtins.max(float(cell_length), 1.0e-12)
    return float(np.clip(scale * neighbor_fraction, 0.0, 1.0))


def coarseninCoefficient2(scale, boundary_energy, mobility):
    return float(scale) * float(boundary_energy) * builtins.max(float(mobility), 0.0)
