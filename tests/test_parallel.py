"""Check the parallel neighbour count matches the serial one"""
import unittest

import numpy as np
from scipy.spatial.distance import cdist

from agent import SPREADER, CORRECTOR
from main import makeSettings, buildAgents
from simulation import getPositions, getStates, runSimulation
from simulation_parallel import countNearby


def serialCount(positions, states, contactRadius, correctionRadius):
    """The same calculation as rollSpread in simulation.py"""
    distances = cdist(positions, positions)
    close = distances < contactRadius
    correctionClose = distances < correctionRadius
    np.fill_diagonal(close, False)
    np.fill_diagonal(correctionClose, False)

    spreaders = close[:, states == SPREADER].sum(axis=1)
    correctors = correctionClose[:, states == CORRECTOR].sum(axis=1)
    return spreaders, correctors


class ParallelCountTests(unittest.TestCase):
    def test_small_example_by_hand(self):
        positions = np.array([[0.0, 0.0], [1.0, 0.0], [10.0, 0.0]])
        states = np.array([SPREADER, CORRECTOR, SPREADER])

        spreaders, correctors = countNearby(positions, states, 2.0, 2.0)

        self.assertEqual(list(spreaders), [0, 1, 0])
        self.assertEqual(list(correctors), [1, 0, 0])

    def test_matches_serial_during_a_real_run(self):
        settings = makeSettings(300, seed=42)
        agents = buildAgents(300, 42, settings)
        radius = settings["contactRadius"]

        for _ in range(6):
            runSimulation(agents, 20, settings)
            positions = getPositions(agents)
            states = np.array(getStates(agents))

            expected = serialCount(positions, states, radius, radius)
            actual = countNearby(positions, states, radius, radius)

            self.assertEqual(list(actual[0]), list(expected[0]))
            self.assertEqual(list(actual[1]), list(expected[1]))


if __name__ == "__main__":
    unittest.main()