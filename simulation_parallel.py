"""Parallel version of the rumour simulation, using Numba"""
import math

import numpy as np
from numba import njit, prange

from agent import UNAWARE, SPREADER, CORRECTOR, STIFLER
from rng import (
    STREAM_BOTH,
    STREAM_HEAR_CORRECTION,
    STREAM_HEAR_RUMOUR,
    STREAM_PICK_SOURCE,
    STREAM_SHARE,
    STREAM_SUBJECT_DENY,
)
from rng_numba import hashFloatU64, hashIndexU64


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


DECISION_NONE = 0
DECISION_SPREAD = 1
DECISION_SILENT = 2
DECISION_SUBJECT = 3
DECISION_IGNORE = 4
DECISION_CORRECT = 5


@njit(cache=True)
def pickSourceU64(positions, states, owner, wantedState, radius, seed, step):
    """Index of the k-th agent with wantedState inside radius, or -1.

    Mirrors simulation.pickSource: candidates are numbered in index order and
    the hashIndex-th one is returned.
    """
    n = states.shape[0]
    count = 0

    for j in range(n):
        if j == owner or states[j] != wantedState:
            continue

        dx = positions[owner, 0] - positions[j, 0]
        dy = positions[owner, 1] - positions[j, 1]

        if math.sqrt(dx * dx + dy * dy) < radius:
            count += 1

    if count == 0:
        return -1

    wanted = hashIndexU64(seed, step, owner, STREAM_PICK_SOURCE, count)
    seen = 0

    for j in range(n):
        if j == owner or states[j] != wantedState:
            continue

        dx = positions[owner, 0] - positions[j, 0]
        dy = positions[owner, 1] - positions[j, 1]

        if math.sqrt(dx * dx + dy * dy) < radius:
            if seen == wanted:
                return j
            seen += 1

    return -1


@njit(parallel=True, cache=True)
def decideEvents(
    positions,
    states,
    gullibility,
    openness,
    sharingTendency,
    isSubject,
    corrGenerationsIn,
    generationsIn,
    contactRadius,
    correctionRadius,
    rumourStrength,
    correctionStrength,
    minInterest,
    subjectDenies,
    seed,
    step,
):
    """Decide the events of one step for every agent, in parallel.

    Counts come from countNearby, randomness from rng_numba. Each thread only
    writes its own slot, so the result does not depend on the thread count.
    """
    n = states.shape[0]

    nearbySpreaders, nearbyCorrectors = countNearby(
        positions, states, contactRadius, correctionRadius
    )

    decisions = np.zeros(n, dtype=np.int64)
    sources = np.full(n, -1, dtype=np.int64)
    generations = np.full(n, -1, dtype=np.int64)

    for i in prange(n):
        rumourChance = 1.0 - (
            1.0 - gullibility[i] * rumourStrength
        ) ** nearbySpreaders[i]
        correctionChance = 1.0 - (
            1.0 - openness[i] * correctionStrength
        ) ** nearbyCorrectors[i]

        if states[i] == UNAWARE:
            hearsRumour = (
                hashFloatU64(seed, step, i, STREAM_HEAR_RUMOUR) < rumourChance
            )
            hearsCorrection = (
                hashFloatU64(seed, step, i, STREAM_HEAR_CORRECTION)
                < correctionChance
            )

            # - keep one message when both land on the same step
            if hearsRumour and hearsCorrection:
                if hashFloatU64(seed, step, i, STREAM_BOTH) < 0.5:
                    hearsRumour = False
                else:
                    hearsCorrection = False

            if hearsRumour:
                source = pickSourceU64(
                    positions, states, i, SPREADER, contactRadius, seed, step
                )
                sources[i] = source

                if source >= 0:
                    if isSubject[i]:
                        if (
                            hashFloatU64(seed, step, i, STREAM_SUBJECT_DENY)
                            < subjectDenies
                        ):
                            decisions[i] = DECISION_SUBJECT
                        else:
                            decisions[i] = DECISION_IGNORE
                    else:
                        shareChance = (
                            minInterest
                            + (1.0 - minInterest) * sharingTendency[i]
                        )

                        if (
                            hashFloatU64(seed, step, i, STREAM_SHARE)
                            < shareChance
                        ):
                            decisions[i] = DECISION_SPREAD
                        else:
                            decisions[i] = DECISION_SILENT

                    generations[i] = generationsIn[source] + 1

            elif hearsCorrection:
                source = pickSourceU64(
                    positions, states, i, CORRECTOR, correctionRadius, seed, step
                )
                sources[i] = source

                if source >= 0:
                    decisions[i] = DECISION_CORRECT
                    generations[i] = corrGenerationsIn[source] + 1

        elif states[i] == SPREADER or states[i] == STIFLER:
            if (
                corrGenerationsIn[i] < 0
                and hashFloatU64(seed, step, i, STREAM_HEAR_CORRECTION)
                < correctionChance
            ):
                source = pickSourceU64(
                    positions, states, i, CORRECTOR, correctionRadius, seed, step
                )
                sources[i] = source

                if source >= 0:
                    decisions[i] = DECISION_CORRECT
                    generations[i] = corrGenerationsIn[source] + 1

    return decisions, sources, generations


def getAgentArrays(agents):
    """The per-agent fields decideEvents needs, as NumPy arrays."""
    n = len(agents)

    gullibility = np.empty(n, dtype=np.float64)
    openness = np.empty(n, dtype=np.float64)
    sharingTendency = np.empty(n, dtype=np.float64)
    isSubject = np.zeros(n, dtype=np.bool_)
    corrGenerations = np.empty(n, dtype=np.int64)
    generations = np.empty(n, dtype=np.int64)

    for i, agent in enumerate(agents):
        gullibility[i] = agent.gullibility
        openness[i] = agent.openness
        sharingTendency[i] = agent.sharingTendency
        isSubject[i] = agent.isSubject
        corrGenerations[i] = agent.corrGeneration
        generations[i] = agent.generation

    return (
        gullibility,
        openness,
        sharingTendency,
        isSubject,
        corrGenerations,
        generations,
    )


def applyDecisions(agents, decisions, sources, generations, time):
    """Apply the decisions from decideEvents, in index order."""
    for i, code in enumerate(decisions):
        if code == DECISION_NONE:
            continue

        agent = agents[i]
        source = int(sources[i])
        generation = int(generations[i])

        if code == DECISION_SPREAD:
            agent.becomeSpreader(source, generation, time)
        elif code == DECISION_SILENT:
            agent.becomeSilentBeliever(source, generation, time)
        elif code == DECISION_SUBJECT:
            agent.becomeSubjectCorrector(source, generation, time)
        elif code == DECISION_IGNORE:
            agent.becomeIgnorer(source, generation, time)
        elif code == DECISION_CORRECT:
            agent.becomeCorrector(source, generation, time)

    return agents


def stepEvents(agents, time, settings):
    """One decision step, computed in parallel."""
    positions = np.array([[agent.x, agent.y] for agent in agents])
    states = np.array([agent.state for agent in agents], dtype=np.int64)

    correctionRadius = settings.get("correctionRadius")
    if correctionRadius is None:
        correctionRadius = settings["contactRadius"]

    fields = getAgentArrays(agents)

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
        settings.get("seed", 0),
        time,
    )

    return applyDecisions(agents, decisions, sources, generations, time)
