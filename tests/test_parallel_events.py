"""Check the parallel decision step gives the same result as the serial one"""
import unittest

import numpy as np

from main import makeSettings, buildAgents
from simulation import rollSpread
from simulation_parallel import (
    DECISION_CORRECT,
    DECISION_IGNORE,
    DECISION_SILENT,
    DECISION_SPREAD,
    DECISION_SUBJECT,
    applyDecisions,
    decideEvents,
    getAgentArrays,
)


def snapshot(agents):
    """The fields that can change when a message reaches an agent."""
    return [
        (a.state, a.counter, a.infector, a.generation, a.corrSource,
         a.corrGeneration, a.changedAt, a.ignored, a.believed, a.heardAt,
         a.isFriend, a.linger, a.friendshipEndedAt, a.avoiding,
         a.beliefDecided)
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

    def test_many_updates_match_the_serial_agent_methods(self):
        settings = makeSettings(300, seed=13)
        serialAgents = buildAgents(300, 13, settings)
        parallelAgents = buildAgents(300, 13, settings)
        decisions = np.zeros(300, dtype=np.int64)
        sources = np.full(300, -1, dtype=np.int64)
        generations = np.zeros(300, dtype=np.int64)
        choices = (
            DECISION_SPREAD,
            DECISION_SILENT,
            DECISION_SUBJECT,
            DECISION_IGNORE,
            DECISION_CORRECT,
        )

        for i in range(200):
            decisions[i] = choices[i % len(choices)]
            sources[i] = (i + 1) % 300
            generations[i] = i % 4

            if i % 2 == 0:
                for agents in (serialAgents, parallelAgents):
                    agents[i].isFriend = True
                    agents[i].linger = True
                    agents[i].loyalty = 0.0 if i % 4 == 0 else 1.0

        for i, code in enumerate(decisions):
            if code == DECISION_SPREAD:
                serialAgents[i].becomeSpreader(sources[i], generations[i], 20)
            elif code == DECISION_SILENT:
                serialAgents[i].becomeSilentBeliever(sources[i], generations[i], 20)
            elif code == DECISION_SUBJECT:
                serialAgents[i].becomeSubjectCorrector(sources[i], generations[i], 20)
            elif code == DECISION_IGNORE:
                serialAgents[i].becomeIgnorer(sources[i], generations[i], 20)
            elif code == DECISION_CORRECT:
                serialAgents[i].becomeCorrector(sources[i], generations[i], 20)

        applyDecisions(parallelAgents, decisions, sources, generations, 20)

        self.assertEqual(snapshot(parallelAgents), snapshot(serialAgents))


if __name__ == "__main__":
    unittest.main()
