"""Check a whole parallel run gives exactly the same result as the serial run"""
import unittest

import numpy as np

from main import makeSettings, buildAgents
from simulation import runSimulation


def snapshot(agents):
    """The changing fields that show each agent's place and state"""
    return [
        (a.x, a.y, a.state, a.infector, a.generation, a.corrSource,
         a.corrGeneration, a.counter, a.visiting, a.stay, a.believed,
         a.ignored, a.avoiding, a.isFriend, a.wasFriend, a.linger,
         a.friendshipEndedAt, a.shunned, a.heardAt, a.changedAt)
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

    def test_thread_count_does_not_change_the_result(self):
        import numba

        settings = makeSettings(200, seed=3)
        results = []

        try:
            for threads in (1, 2, numba.config.NUMBA_NUM_THREADS):
                numba.set_num_threads(threads)
                agents = buildAgents(200, 3, settings)
                counts = runSimulation(agents, 80, settings, parallel=True)
                results.append((counts[0], snapshot(agents)))
        finally:
            numba.set_num_threads(numba.config.NUMBA_NUM_THREADS)

        for counts, agents in results[1:]:
            self.assertTrue(np.array_equal(counts, results[0][0]))
            self.assertEqual(agents, results[0][1])


if __name__ == "__main__":
    unittest.main()
