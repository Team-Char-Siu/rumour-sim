"""Tests for the deterministic random numbers."""
import unittest

from rng import hashFloat, hashIndex
from simulation import makeAgents, runSimulation
import main


class TestHashFloat(unittest.TestCase):
    def testSameArgumentsGiveSameValue(self):
        self.assertEqual(hashFloat(42, 0, 3, 1), hashFloat(42, 0, 3, 1))

    def testDifferentSeedGivesDifferentValue(self):
        self.assertNotEqual(hashFloat(42, 0, 3, 1), hashFloat(7, 0, 3, 1))

    def testDifferentAgentGivesDifferentValue(self):
        self.assertNotEqual(hashFloat(42, 0, 3, 1), hashFloat(42, 0, 4, 1))

    def testDifferentStepGivesDifferentValue(self):
        self.assertNotEqual(hashFloat(42, 0, 3, 1), hashFloat(42, 1, 3, 1))

    def testValuesStayInRange(self):
        for step in range(20):
            for agent in range(50):
                value = hashFloat(9, step, agent, 5)
                self.assertGreaterEqual(value, 0.0)
                self.assertLess(value, 1.0)

    def testHashIndexStaysInsideCount(self):
        for agent in range(100):
            self.assertLess(hashIndex(3, 0, agent, 11, 7), 7)


class TestMakeAgentsReproducible(unittest.TestCase):
    def testSameSeedGivesSameTraits(self):
        first = makeAgents(60, 42, 0.2, 15)
        second = makeAgents(60, 42, 0.2, 15)
        for a, b in zip(first, second):
            self.assertEqual(a.group, b.group)
            self.assertAlmostEqual(a.gullibility, b.gullibility)

    def testDifferentSeedGivesDifferentTraits(self):
        first = makeAgents(60, 42, 0.2, 15)
        second = makeAgents(60, 7, 0.2, 15)
        self.assertNotEqual(
            [a.gullibility for a in first],
            [b.gullibility for b in second],
        )


class TestWholeRunIsReproducible(unittest.TestCase):
    def runOnce(self, seed):
        settings = main.makeSettings(200, seed=seed)
        agents = main.buildAgents(200, seed, settings)
        counts, _, _ = runSimulation(agents, 40, settings)
        return counts.tolist()

    def testSameSeedGivesTheSameRun(self):
        self.assertEqual(self.runOnce(11), self.runOnce(11))

    def testDifferentSeedGivesADifferentRun(self):
        self.assertNotEqual(self.runOnce(11), self.runOnce(12))


if __name__ == "__main__":
    unittest.main()