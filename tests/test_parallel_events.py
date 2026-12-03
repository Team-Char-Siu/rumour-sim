"""Check the parallel decision step gives the same result as the serial one"""
import unittest

import numpy as np

from main import makeSettings, buildAgents
from simulation import rollSpread
from simulation_parallel import applyDecisions, decideEvents, getAgentArrays


def snapshot(agents):
    """Every field rollSpread can change."""
    return [
        (a.state, a.infector, a.generation, a.corrGeneration, a.counter)
        for a in agents
    ]


class DecideEventTests(unittest.TestCase):
    def compareOneStep(self, size, seed, step):
        settings = makeSettings(size, seed=seed)

        correctionRadius = settings.get("correctionRadius")
        if correctionRadius is None:
            correctionRadius = settings["contactRadius"]

        serialAgents = buildAgents(size, seed, settings)
        parallelAgents = buildAgents(size, seed, settings)

        rollSpread(
            serialAgents,
            step,
            settings["contactRadius"],
            settings["rumourStrength"],
            settings["correctionStrength"],
            settings.get("minInterest", 0.5),
            settings.get("subjectDenies", 1.0),
            correctionRadius,
            seed,
        )

        positions = np.array([[a.x, a.y] for a in parallelAgents])
        states = np.array([a.state for a in parallelAgents], dtype=np.int64)
        fields = getAgentArrays(parallelAgents)

        decisions, sources, generations = decideEvents(
            positions,
            states,
            fields[0],
            fields[1],
            fields[2],
            fields[3],
            fields[4],
            fields[5],
            settings["contactRadius"],
            correctionRadius,
            settings["rumourStrength"],
            settings["correctionStrength"],
            settings.get("minInterest", 0.5),
            settings.get("subjectDenies", 1.0),
            seed,
            step,
        )

        applyDecisions(parallelAgents, decisions, sources, generations, step)

        self.assertEqual(snapshot(parallelAgents), snapshot(serialAgents))

    def test_matches_serial_on_the_first_step(self):
        self.compareOneStep(200, 42, 0)

    def test_matches_serial_mid_run(self):
        for step in (10, 40, 120):
            with self.subTest(step=step):
                self.compareOneStep(300, 7, step)

    def test_two_calls_give_the_same_answer(self):
        settings = makeSettings(200, seed=5)
        agents = buildAgents(200, 5, settings)

        positions = np.array([[a.x, a.y] for a in agents])
        states = np.array([a.state for a in agents], dtype=np.int64)
        fields = getAgentArrays(agents)

        args = (positions, states) + fields + (
            settings["contactRadius"],
            settings["contactRadius"],
            settings["rumourStrength"],
            settings["correctionStrength"],
            0.5,
            1.0,
            5,
            12,
        )

        first = decideEvents(*args)
        second = decideEvents(*args)

        for a, b in zip(first, second):
            self.assertTrue(np.array_equal(a, b))


if __name__ == "__main__":
    unittest.main()
