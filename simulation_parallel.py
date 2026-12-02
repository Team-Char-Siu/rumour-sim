"""Parallel version of the rumour simulation, using Numba"""
import math

import numpy as np
from numba import njit, prange

from agent import SPREADER, CORRECTOR


@njit(parallel=True, cache=True)
def countNearby(positions, states, contactRadius, correctionRadius):
    """Count nearby spreaders and correctors for every agent, in parallel"""
    n = positions.shape[0]
    nearbySpreaders = np.zeros(n, dtype=np.int64)
    nearbyCorrectors = np.zeros(n, dtype=np.int64)

    for i in prange(n):
        spreaders = 0
        correctors = 0

        for j in range(n):
            if i == j:
                continue

            dx = positions[i, 0] - positions[j, 0]
            dy = positions[i, 1] - positions[j, 1]
            distance = math.sqrt(dx * dx + dy * dy)

            if states[j] == SPREADER and distance < contactRadius:
                spreaders += 1

            if states[j] == CORRECTOR and distance < correctionRadius:
                correctors += 1

        nearbySpreaders[i] = spreaders
        nearbyCorrectors[i] = correctors

    return nearbySpreaders, nearbyCorrectors