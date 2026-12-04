"""Parallel version of the rumour simulation, using Numba"""
import math

import numpy as np
from numba import njit, prange

from agent import UNAWARE, SPREADER, CORRECTOR, STIFLER, HOW_LONG
from rng import (
    STREAM_BOTH,
    STREAM_HEAR_CORRECTION,
    STREAM_HEAR_RUMOUR,
    STREAM_PICK_SOURCE,
    STREAM_SHARE,
    STREAM_SUBJECT_DENY,
    STREAM_WALK_X,
    STREAM_WALK_Y,
    STREAM_TRAVEL,
    STREAM_TRAVEL_GROUP,
    STREAM_WANDER_X,
    STREAM_WANDER_Y,
    STREAM_BREAKUP,
    STREAM_AVOID,
)
from rng_numba import hashFloatU64, hashIndexU64

BOX = 100.0
NO_VISIT = -2
PROBE_SPACING = 1000003
NO_TIME = -9223372036854775808


@njit(cache=True)
def _clamp(value):
    return min(BOX, max(0.0, value))


@njit(cache=True)
def _hypot(x, y):
    """use the same scaled distance steps in both versions."""
    x = abs(x)
    y = abs(y)

    if x < y:
        x, y = y, x
    if x == 0.0:
        return 0.0

    ratio = y / x
    squaredRatio = _roundedProduct(ratio, ratio)
    return x * math.sqrt(1.0 + squaredRatio)


@njit(cache=True, inline="never")
def _roundedProduct(left, right):
    """keep the same rounded multiplication as the python movement code."""
    return left * right


@njit(cache=True)
def _randomWalk(x, y, seed, agentId, step, stepSize):
    offsetX = 2.0 * hashFloatU64(seed, step, agentId, STREAM_WALK_X) - 1.0
    offsetY = 2.0 * hashFloatU64(seed, step, agentId, STREAM_WALK_Y) - 1.0
    x += _roundedProduct(stepSize, offsetX)
    y += _roundedProduct(stepSize, offsetY)
    return _clamp(x), _clamp(y)


@njit(cache=True)
def _moveOne(i, x, y, groups, visiting, stays, seeds, agentIds,
             centres, stepSize, travelChance, travelSpeed, leash,
             stayLength, step):
    visit = visiting[i]

    canTravel = (
        groups[i] != -1
        and visit == NO_VISIT
        and hashFloatU64(seeds[i], step, agentIds[i], STREAM_TRAVEL)
        < travelChance
    )

    if canTravel:
        group = groups[i]
        position = hashIndexU64(
            seeds[i], step, agentIds[i], STREAM_TRAVEL_GROUP, 3
        )
        visit = position if position < group else position + 1
        visiting[i] = visit
        stays[i] = stayLength

    target = visit if visit != NO_VISIT else groups[i]

    if target == -1:
        x, y = _randomWalk(x, y, seeds[i], agentIds[i], step, stepSize)
        return x, y

    changeX = centres[target, 0] - x
    changeY = centres[target, 1] - y
    distance = _hypot(changeX, changeY)

    if distance > leash:
        speed = min(distance, travelSpeed)
        x += speed * changeX / distance
        y += speed * changeY / distance
    else:
        x, y = _randomWalk(x, y, seeds[i], agentIds[i], step, stepSize)
        changeX = x - centres[target, 0]
        changeY = y - centres[target, 1]
        distance = _hypot(changeX, changeY)

        if distance > leash:
            x = centres[target, 0] + changeX * leash / distance
            y = centres[target, 1] + changeY * leash / distance

        if visit != NO_VISIT:
            stays[i] -= 1
            if stays[i] <= 0:
                visiting[i] = NO_VISIT

    return _clamp(x), _clamp(y)


@njit(cache=True)
def _segmentDistance(startX, startY, endX, endY, centreX, centreY):
    changeX = endX - startX
    changeY = endY - startY
    lengthSquared = changeX * changeX + changeY * changeY

    if lengthSquared == 0.0:
        return _hypot(startX - centreX, startY - centreY)

    progress = (
        (centreX - startX) * changeX + (centreY - startY) * changeY
    ) / lengthSquared
    progress = max(0.0, min(1.0, progress))
    closestX = startX + progress * changeX
    closestY = startY + progress * changeY
    return _hypot(closestX - centreX, closestY - centreY)


@njit(cache=True)
def _safeMove(startX, startY, desiredX, desiredY, centreX, centreY,
              radius, side):
    if radius <= 0.0:
        return desiredX, desiredY

    desiredX = _clamp(desiredX)
    desiredY = _clamp(desiredY)
    safeRadius = radius + 1e-6
    changeX = startX - centreX
    changeY = startY - centreY
    distance = _hypot(changeX, changeY)

    if distance < safeRadius:
        angle = 0.0 if distance == 0.0 else math.atan2(changeY, changeX)
        escapeX = centreX + safeRadius * math.cos(angle)
        escapeY = centreY + safeRadius * math.sin(angle)

        if 0.0 <= escapeX <= BOX and 0.0 <= escapeY <= BOX:
            return escapeX, escapeY

        for angleStep in range(72):
            angle = angleStep * math.pi / 36.0
            x = centreX + safeRadius * math.cos(angle)
            y = centreY + safeRadius * math.sin(angle)
            if 0.0 <= x <= BOX and 0.0 <= y <= BOX:
                return x, y

        raise ValueError("No feasible avoidance point")

    if _segmentDistance(startX, startY, desiredX, desiredY,
                        centreX, centreY) >= radius:
        return desiredX, desiredY

    normalX = changeX / distance
    normalY = changeY / distance
    moveLength = min(2.0, _hypot(desiredX - startX, desiredY - startY))
    directionX = -side * normalY
    directionY = side * normalX

    for choice in range(3):
        if choice == 0:
            dx, dy = directionX, directionY
        elif choice == 1:
            dx, dy = -directionX, -directionY
        else:
            dx, dy = normalX, normalY

        x = _clamp(startX + moveLength * dx)
        y = _clamp(startY + moveLength * dy)
        if _segmentDistance(startX, startY, x, y,
                            centreX, centreY) >= radius:
            return x, y

    return startX, startY


@njit(cache=True)
def _wanderCandidate(startX, startY, seed, agentId, step, attempt, stepSize):
    offsetX = 2.0 * hashFloatU64(
        seed, step, agentId, STREAM_WANDER_X * PROBE_SPACING + attempt
    ) - 1.0
    offsetY = 2.0 * hashFloatU64(
        seed, step, agentId, STREAM_WANDER_Y * PROBE_SPACING + attempt
    ) - 1.0
    return startX + stepSize * offsetX, startY + stepSize * offsetY


@njit(parallel=True, cache=True)
def moveAndTickArrays(x, y, states, counters, groups, visiting, stays,
                      friends, linger, avoiding, routeSides, seeds, agentIds,
                      centres, subjectIndex, stepSize, travelChance,
                      travelSpeed, leash, stayLength, avoidRadius,
                      avoidVisualBuffer, step):
    """move agents that do not depend on each other, then tick their timers."""
    n = len(x)

    if subjectIndex >= 0:
        i = subjectIndex
        x[i], y[i] = _moveOne(
            i, x[i], y[i], groups, visiting, stays, seeds, agentIds,
            centres, stepSize, travelChance, travelSpeed, leash,
            stayLength, step,
        )

    if subjectIndex >= 0:
        centreX = x[subjectIndex]
        centreY = y[subjectIndex]
        hasSubject = True
    else:
        centreX = 0.0
        centreY = 0.0
        hasSubject = False

    for i in prange(n):
        if i == subjectIndex:
            continue

        startX = x[i]
        startY = y[i]
        x[i], y[i] = _moveOne(
            i, startX, startY, groups, visiting, stays, seeds, agentIds,
            centres, stepSize, travelChance, travelSpeed, leash,
            stayLength, step,
        )

        if not hasSubject:
            continue

        changeX = x[i] - centreX
        changeY = y[i] - centreY
        distance = _hypot(changeX, changeY)
        lingerDistance = max(1.0, avoidRadius * 0.8)

        if friends[i] and linger[i] and distance > lingerDistance:
            x[i] = centreX + changeX * lingerDistance / distance
            y[i] = centreY + changeY * lingerDistance / distance

        if not avoiding[i] or avoidRadius <= 0.0:
            continue

        changeX = startX - centreX
        changeY = startY - centreY
        distance = _hypot(changeX, changeY)
        outerRadius = avoidRadius * avoidVisualBuffer
        desiredX = x[i]
        desiredY = y[i]
        target = visiting[i] if visiting[i] != NO_VISIT else groups[i]

        if target != -1:
            groupX = centres[target, 0]
            groupY = centres[target, 1]
            centreBlocked = (
                _hypot(groupX - centreX, groupY - centreY)
                < outerRadius + stepSize
            )
            insideGroup = _hypot(startX - groupX, startY - groupY) <= leash

            if centreBlocked and insideGroup:
                desiredX = startX
                desiredY = startY

                for attempt in range(16):
                    candidateX, candidateY = _wanderCandidate(
                        startX, startY, seeds[i], agentIds[i], step,
                        attempt, stepSize,
                    )

                    if not (0.0 <= candidateX <= BOX and 0.0 <= candidateY <= BOX):
                        continue
                    if _hypot(candidateX - groupX, candidateY - groupY) > leash:
                        continue
                    if _hypot(candidateX - centreX, candidateY - centreY) < outerRadius:
                        continue
                    if _segmentDistance(startX, startY, candidateX, candidateY,
                                        centreX, centreY) < avoidRadius:
                        continue

                    desiredX = candidateX
                    desiredY = candidateY
                    break

        if avoidRadius < distance < outerRadius:
            pressure = stepSize * (outerRadius - distance)
            pressure /= max(outerRadius - avoidRadius, 1e-9)
            desiredX += pressure * changeX / distance
            desiredY += pressure * changeY / distance

        x[i], y[i] = _safeMove(
            startX, startY, desiredX, desiredY, centreX, centreY,
            avoidRadius, routeSides[i],
        )

    for i in prange(n):
        if states[i] == SPREADER or states[i] == CORRECTOR:
            counters[i] -= 1
            if counters[i] <= 0:
                states[i] = STIFLER


@njit(parallel=True, cache=True)
def countNearbyAvoiders(positions, avoiding, subjectX, subjectY, radiusSquared):
    """count nearby avoiders across threads."""
    count = 0
    for i in prange(len(avoiding)):
        if avoiding[i]:
            dx = positions[i, 0] - subjectX
            dy = positions[i, 1] - subjectY
            if dx * dx + dy * dy < radiusSquared:
                count += 1
    return count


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


def moveAgentsAndTick(agents, step, settings, subjectIndex):
    """move and tick agents with the compiled parallel loop."""
    from movement import GROUP_CENTRES

    n = len(agents)
    x = np.empty(n, dtype=np.float64)
    y = np.empty(n, dtype=np.float64)
    states = np.empty(n, dtype=np.int64)
    counters = np.empty(n, dtype=np.int64)
    groups = np.empty(n, dtype=np.int64)
    visiting = np.empty(n, dtype=np.int64)
    stays = np.empty(n, dtype=np.int64)
    friends = np.empty(n, dtype=np.bool_)
    linger = np.empty(n, dtype=np.bool_)
    avoiding = np.empty(n, dtype=np.bool_)
    routeSides = np.empty(n, dtype=np.int64)
    seeds = np.empty(n, dtype=np.int64)
    agentIds = np.empty(n, dtype=np.int64)

    for i, agent in enumerate(agents):
        x[i] = agent.x
        y[i] = agent.y
        states[i] = agent.state
        counters[i] = agent.counter
        groups[i] = agent.group
        visiting[i] = NO_VISIT if agent.visiting is None else agent.visiting
        stays[i] = agent.stay
        friends[i] = agent.isFriend
        linger[i] = agent.linger
        avoiding[i] = agent.avoiding
        routeSides[i] = agent.routeSide
        seeds[i] = agent.rngSeed
        agentIds[i] = agent.agentId

    centres = np.asarray(GROUP_CENTRES, dtype=np.float64)
    moveAndTickArrays(
        x, y, states, counters, groups, visiting, stays, friends, linger,
        avoiding, routeSides, seeds, agentIds, centres, subjectIndex,
        settings["stepSize"], settings["travelChance"],
        settings["travelSpeed"], settings["leash"], settings["stayLength"],
        settings.get("avoidRadius", 7),
        settings.get("avoidVisualBuffer", 1.15), step,
    )

    for i, agent in enumerate(agents):
        agent.x = x[i]
        agent.y = y[i]
        agent.state = int(states[i])
        agent.counter = int(counters[i])
        agent.visiting = None if visiting[i] == NO_VISIT else int(visiting[i])
        agent.stay = int(stays[i])

    return agents


@njit(parallel=True, cache=True)
def applyDecisionArrays(
    states, counters, infector, generationsOut, corrSource, corrGeneration,
    changedAt, ignored, believed, heardAt, isFriend, linger, friendshipEndedAt,
    avoiding, beliefDecided, loyalties, avoidChance, correctionDuration,
    rngSeeds, agentIds, decisions, sources, generations, time,
):
    """Apply each event to its own row of agent data."""
    for i in prange(len(decisions)):
        code = decisions[i]
        if code == DECISION_NONE:
            continue

        source = sources[i]
        generation = generations[i]

        if code == DECISION_SPREAD or code == DECISION_SILENT:
            states[i] = SPREADER
            counters[i] = HOW_LONG
            infector[i] = source
            generationsOut[i] = generation
            changedAt[i] = time

            if not beliefDecided[i]:
                beliefDecided[i] = True
                believed[i] = True

                if isFriend[i]:
                    if hashFloatU64(
                        rngSeeds[i], time, agentIds[i], STREAM_BREAKUP
                    ) >= loyalties[i]:
                        isFriend[i] = False
                        linger[i] = False
                        friendshipEndedAt[i] = time
                        avoiding[i] = True
                else:
                    avoiding[i] = (
                        hashFloatU64(
                            rngSeeds[i], time, agentIds[i], STREAM_AVOID
                        ) < avoidChance[i]
                    )

            if heardAt[i] == NO_TIME:
                heardAt[i] = time

            if code == DECISION_SILENT:
                states[i] = STIFLER
                counters[i] = 0

        elif code == DECISION_SUBJECT:
            infector[i] = source
            generationsOut[i] = generation
            if heardAt[i] == NO_TIME:
                heardAt[i] = time
            states[i] = CORRECTOR
            counters[i] = correctionDuration[i]
            corrSource[i] = -1
            corrGeneration[i] = 0
            changedAt[i] = time
            believed[i] = False
            avoiding[i] = False

        elif code == DECISION_IGNORE:
            states[i] = STIFLER
            counters[i] = 0
            infector[i] = source
            generationsOut[i] = generation
            changedAt[i] = time
            ignored[i] = True
            believed[i] = False
            avoiding[i] = False
            if heardAt[i] == NO_TIME:
                heardAt[i] = time

        elif code == DECISION_CORRECT:
            states[i] = CORRECTOR
            counters[i] = correctionDuration[i]
            corrSource[i] = source
            corrGeneration[i] = generation
            changedAt[i] = time
            believed[i] = False
            avoiding[i] = False


def applyDecisions(agents, decisions, sources, generations, time):
    """Update agents with events, using threads for larger event batches."""
    eventIndices = np.flatnonzero(decisions)
    eventCount = len(eventIndices)

    if eventCount == 0:
        return agents

    if eventCount < 128:
        for i in eventIndices:
            agent = agents[i]
            source = int(sources[i])
            generation = int(generations[i])

            if decisions[i] == DECISION_SPREAD:
                agent.becomeSpreader(source, generation, time)
            elif decisions[i] == DECISION_SILENT:
                agent.becomeSilentBeliever(source, generation, time)
            elif decisions[i] == DECISION_SUBJECT:
                agent.becomeSubjectCorrector(source, generation, time)
            elif decisions[i] == DECISION_IGNORE:
                agent.becomeIgnorer(source, generation, time)
            elif decisions[i] == DECISION_CORRECT:
                agent.becomeCorrector(source, generation, time)

        return agents

    states = np.empty(eventCount, dtype=np.int64)
    counters = np.empty(eventCount, dtype=np.int64)
    infector = np.empty(eventCount, dtype=np.int64)
    generationsOut = np.empty(eventCount, dtype=np.int64)
    corrSource = np.empty(eventCount, dtype=np.int64)
    corrGeneration = np.empty(eventCount, dtype=np.int64)
    changedAt = np.empty(eventCount, dtype=np.int64)
    ignored = np.empty(eventCount, dtype=np.bool_)
    believed = np.empty(eventCount, dtype=np.bool_)
    heardAt = np.empty(eventCount, dtype=np.int64)
    isFriend = np.empty(eventCount, dtype=np.bool_)
    linger = np.empty(eventCount, dtype=np.bool_)
    friendshipEndedAt = np.empty(eventCount, dtype=np.int64)
    avoiding = np.empty(eventCount, dtype=np.bool_)
    beliefDecided = np.empty(eventCount, dtype=np.bool_)
    loyalties = np.empty(eventCount, dtype=np.float64)
    avoidChance = np.empty(eventCount, dtype=np.float64)
    correctionDuration = np.empty(eventCount, dtype=np.int64)
    rngSeeds = np.empty(eventCount, dtype=np.int64)
    agentIds = np.empty(eventCount, dtype=np.int64)
    eventDecisions = decisions[eventIndices]
    eventSources = sources[eventIndices]
    eventGenerations = generations[eventIndices]

    for row, i in enumerate(eventIndices):
        agent = agents[i]
        states[row] = agent.state
        counters[row] = agent.counter
        infector[row] = agent.infector
        generationsOut[row] = agent.generation
        corrSource[row] = agent.corrSource
        corrGeneration[row] = agent.corrGeneration
        changedAt[row] = agent.changedAt
        ignored[row] = agent.ignored
        believed[row] = agent.believed
        heardAt[row] = NO_TIME if agent.heardAt is None else agent.heardAt
        isFriend[row] = agent.isFriend
        linger[row] = agent.linger
        friendshipEndedAt[row] = (
            NO_TIME if agent.friendshipEndedAt is None else agent.friendshipEndedAt
        )
        avoiding[row] = agent.avoiding
        beliefDecided[row] = agent.beliefDecided
        loyalties[row] = agent.loyalty
        avoidChance[row] = agent.avoidChance
        correctionDuration[row] = agent.correctionDuration
        rngSeeds[row] = agent.rngSeed
        agentIds[row] = agent.agentId

    applyDecisionArrays(
        states, counters, infector, generationsOut, corrSource, corrGeneration,
        changedAt, ignored, believed, heardAt, isFriend, linger,
        friendshipEndedAt, avoiding, beliefDecided, loyalties, avoidChance,
        correctionDuration, rngSeeds, agentIds, eventDecisions, eventSources,
        eventGenerations, time,
    )

    for row, i in enumerate(eventIndices):
        agent = agents[i]
        agent.state = int(states[row])
        agent.counter = int(counters[row])
        agent.infector = int(infector[row])
        agent.generation = int(generationsOut[row])
        agent.corrSource = int(corrSource[row])
        agent.corrGeneration = int(corrGeneration[row])
        agent.changedAt = int(changedAt[row])
        agent.ignored = bool(ignored[row])
        agent.believed = bool(believed[row])
        agent.heardAt = None if heardAt[row] == NO_TIME else int(heardAt[row])
        agent.isFriend = bool(isFriend[row])
        agent.linger = bool(linger[row])
        agent.friendshipEndedAt = (
            None if friendshipEndedAt[row] == NO_TIME
            else int(friendshipEndedAt[row])
        )
        agent.avoiding = bool(avoiding[row])
        agent.beliefDecided = bool(beliefDecided[row])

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
