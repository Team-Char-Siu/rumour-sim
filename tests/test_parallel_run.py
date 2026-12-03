"""Check a whole parallel run gives exactly the same result as the serial run"""
import unittest

import numpy as np

from main import makeSettings, buildAgents
from simulation import runSimulation


def snapshot(agents):
    """The fields that describe where every agent is and what it believes"""
    return [
        (a.x, a.y, a.state, a.infector, a.generation, a.corrGeneration,
         a.counter, a.believed, a.avoiding, a.isFriend)
        for a in agents
    ]


def runBoth(size, seed, steps):
    settings = makeSettings(size, seed=seed)

    serialAgents = buildAgents(size, seed, settings)
    serialCounts = runSimulation(serialAgents, steps, settings)

    parallelAgents = buildAgents(size, seed, settings)
    parallelCounts = runSimulation(parallelAgents, steps, settings, parallel=True)

    return serialAgents, serialCounts, parallelAgents, parallelCounts


class ParallelRunTests(unittest.TestCase):
    def test_whole_run_matches_serial(self):
        serialAgents, serialCounts, parallelAgents, parallelCounts = runBoth(300, 42, 150)

        for serial, parallel in zip(serialCounts, parallelCounts):
            self.assertTrue(np.array_equal(serial, parallel))

        self.assertEqual(snapshot(parallelAgents), snapshot(serialAgents))

    def test_run_with_corrections_matches_serial(self):
        # - seed 3 with 200 agents has correctors from about step 49
        serialAgents, serialCounts, parallelAgents, parallelCounts = runBoth(200, 3, 120)

        self.assertGreater(serialCounts[0][:, 2].max(), 0)

        for serial, parallel in zip(serialCounts, parallelCounts):
            self.assertTrue(np.array_equal(serial, parallel))

        self.assertEqual(snapshot(parallelAgents), snapshot(serialAgents))


if __name__ == "__main__":
    unittest.main()