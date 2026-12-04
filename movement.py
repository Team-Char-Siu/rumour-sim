"""Movement for agents, group visits and avoidance"""
import math

from agent import NO_GROUP
from rng import (
    hashFloat,
    hashIndex,
    hashProbe,
    STREAM_POINT_X,
    STREAM_POINT_Y,
    STREAM_WALK_X,
    STREAM_WALK_Y,
    STREAM_TRAVEL,
    STREAM_TRAVEL_GROUP,
    STREAM_WANDER_X,
    STREAM_WANDER_Y,
)

BOX = 100
GROUP_CENTRES = [(25, 25), (75, 25), (25, 75), (75, 75)]
GROUP_NAMES = ["A", "B", "C", "D"]


def distance2D(changeX, changeY):
    """return a stable distance using the same steps as the numba path."""
    changeX = abs(changeX)
    changeY = abs(changeY)

    if changeX < changeY:
        changeX, changeY = changeY, changeX
    if changeX == 0:
        return 0.0

    ratio = changeY / changeX
    return changeX * math.sqrt(1.0 + ratio * ratio)


def distanceBetween(start, end):
    """find the distance between two points in the box."""
    return distance2D(start[0] - end[0], start[1] - end[1])


def configureGroups(edge):
    """Move group centres closer to or further from edges"""
    if not 0 < edge < 50:
        raise ValueError("group spread must be between 0 and 50")

    GROUP_CENTRES[:] = [
        (edge, edge),
        (100 - edge, edge),
        (edge, 100 - edge),
        (100 - edge, 100 - edge),
    ]


def randomPointNear(centre, radius, seed=0, step=0, agentId=0):
    """Pick a random point inside a circle

    square root stops points bunching at centre
    """
    angle = 2 * math.pi * hashFloat(seed, step, agentId, STREAM_POINT_X)
    distance = radius * math.sqrt(
        hashFloat(seed, step, agentId, STREAM_POINT_Y)
    )

    x = centre[0] + distance * math.cos(angle)
    y = centre[1] + distance * math.sin(angle)

    return x, y


def randomPointInBox(seed=0, step=0, agentId=0):
    """Pick a random point inside box"""
    x = BOX * hashFloat(seed, step, agentId, STREAM_POINT_X)
    y = BOX * hashFloat(seed, step, agentId, STREAM_POINT_Y)

    return x, y


def clampToBox(agent):
    """Keep agent inside box"""
    agent.x = min(BOX, max(0, agent.x))
    agent.y = min(BOX, max(0, agent.y))


def randomWalk(agent, stepSize, step=0):
    """Move agent by small random amount"""
    agent.x += stepSize * (
        2 * hashFloat(agent.rngSeed, step, agent.agentId, STREAM_WALK_X) - 1
    )
    agent.y += stepSize * (
        2 * hashFloat(agent.rngSeed, step, agent.agentId, STREAM_WALK_Y) - 1
    )
    clampToBox(agent)


def currentTarget(agent):
    """Group agent is heading to"""
    if agent.visiting is not None:
        return agent.visiting

    return agent.group


def moveAgent(agent, stepSize, travelChance, travelSpeed, leash, stayLength,
              step=0):
    """Move one agent around its group or towards visited group"""
    canTravel = (
        agent.group != NO_GROUP
        and agent.visiting is None
        and hashFloat(agent.rngSeed, step, agent.agentId, STREAM_TRAVEL)
        < travelChance
    )

    if canTravel:
        otherGroups = [
            group for group in range(4) if group != agent.group
        ]
        position = hashIndex(
            agent.rngSeed,
            step,
            agent.agentId,
            STREAM_TRAVEL_GROUP,
            len(otherGroups),
        )
        agent.visiting = otherGroups[position]
        agent.stay = stayLength

    target = currentTarget(agent)

    if target == NO_GROUP:
        randomWalk(agent, stepSize, step)
        return

    centre = GROUP_CENTRES[target]
    changeX = centre[0] - agent.x
    changeY = centre[1] - agent.y
    distance = distance2D(changeX, changeY)

    if distance > leash:
        # move back to group
        speed = min(distance, travelSpeed)
        agent.x += speed * changeX / distance
        agent.y += speed * changeY / distance
    else:
        randomWalk(agent, stepSize, step)

        # keep agent inside group circle
        changeX = agent.x - centre[0]
        changeY = agent.y - centre[1]
        distance = distance2D(changeX, changeY)

        if distance > leash:
            agent.x = centre[0] + changeX * leash / distance
            agent.y = centre[1] + changeY * leash / distance

        if agent.visiting is not None:
            agent.stay -= 1

            if agent.stay <= 0:
                agent.visiting = None

    clampToBox(agent)


def segmentDistance(start, end, centre):
    """Shortest distance from centre to movement path"""
    changeX = end[0] - start[0]
    changeY = end[1] - start[1]
    lengthSquared = changeX * changeX + changeY * changeY

    if lengthSquared == 0:
        return distance2D(start[0] - centre[0], start[1] - centre[1])

    # closest point on path to centre
    progress = (
        (centre[0] - start[0]) * changeX
        + (centre[1] - start[1]) * changeY
    ) / lengthSquared
    progress = max(0, min(1, progress))

    closestX = start[0] + progress * changeX
    closestY = start[1] + progress * changeY

    return distance2D(closestX - centre[0], closestY - centre[1])


def safeMove(start, desired, centre, radius, side=1):
    """Move agent without crossing subject"""
    if radius <= 0:
        return desired

    # keep destination inside box
    desiredX = min(BOX, max(0, desired[0]))
    desiredY = min(BOX, max(0, desired[1]))
    desired = (desiredX, desiredY)

    safeRadius = radius + 1e-6
    changeX = start[0] - centre[0]
    changeY = start[1] - centre[1]
    distance = distance2D(changeX, changeY)

    # agent too close so put just outside radius
    if distance < safeRadius:
        if distance == 0:
            angle = 0
        else:
            angle = math.atan2(changeY, changeX)

        escapeX = centre[0] + safeRadius * math.cos(angle)
        escapeY = centre[1] + safeRadius * math.sin(angle)
        escape = (escapeX, escapeY)

        if 0 <= escapeX <= BOX and 0 <= escapeY <= BOX:
            return escape

        # try around edge if direct escape fails
        for angleStep in range(72):
            angle = angleStep * math.pi / 36
            x = centre[0] + safeRadius * math.cos(angle)
            y = centre[1] + safeRadius * math.sin(angle)

            if 0 <= x <= BOX and 0 <= y <= BOX:
                return (x, y)

        raise ValueError("No feasible avoidance point")

    # normal move is safe
    if segmentDistance(start, desired, centre) >= radius:
        return desired

    # try sideways around subject
    normalX = changeX / distance
    normalY = changeY / distance
    moveLength = min(2, distanceBetween(start, desired))

    directions = [
        (-side * normalY, side * normalX),
        (side * normalY, -side * normalX),
        (normalX, normalY),
    ]

    for directionX, directionY in directions:
        x = start[0] + moveLength * directionX
        y = start[1] + moveLength * directionY
        candidate = (
            min(BOX, max(0, x)),
            min(BOX, max(0, y)),
        )

        if segmentDistance(start, candidate, centre) >= radius:
            return candidate

    # no safe direction so stay put
    return start


def wanderCandidate(start, agent, stepSize, step, attempt):
    """One hashed attempt at a safe wandering point"""
    offsetX = 2 * hashProbe(
        agent.rngSeed, step, agent.agentId, STREAM_WANDER_X, attempt
    ) - 1
    offsetY = 2 * hashProbe(
        agent.rngSeed, step, agent.agentId, STREAM_WANDER_Y, attempt
    ) - 1

    return (
        start[0] + stepSize * offsetX,
        start[1] + stepSize * offsetY,
    )


def moveAgents(
    agents,
    stepSize,
    travelChance,
    travelSpeed,
    leash,
    stayLength,
    subject=None,
    avoidRadius=0,
    avoidVisualBuffer=1.15,
    step=0,
):
    """Move agents then apply friendship and avoidance"""
    if subject is not None:
        moveAgent(
            subject,
            stepSize,
            travelChance,
            travelSpeed,
            leash,
            stayLength,
            step,
        )

    if subject is None:
        centre = None
    else:
        centre = (subject.x, subject.y)

    for agent in agents:
        if agent is subject:
            continue

        start = (agent.x, agent.y)
        moveAgent(
            agent,
            stepSize,
            travelChance,
            travelSpeed,
            leash,
            stayLength,
            step,
        )

        if centre is None:
            continue

        changeX = agent.x - centre[0]
        changeY = agent.y - centre[1]
        distance = distance2D(changeX, changeY)

        # keep lingering friends close to subject
        lingerDistance = max(1, avoidRadius * 0.8)

        if agent.isFriend and agent.linger and distance > lingerDistance:
            agent.x = centre[0] + changeX * lingerDistance / distance
            agent.y = centre[1] + changeY * lingerDistance / distance

        if not agent.avoiding or avoidRadius <= 0:
            continue

        # avoid based on start position
        changeX = start[0] - centre[0]
        changeY = start[1] - centre[1]
        distance = distance2D(changeX, changeY)

        outerRadius = avoidRadius * avoidVisualBuffer
        desired = (agent.x, agent.y)
        target = currentTarget(agent)

        # - blocked group centre should not become a ring destination
        if target != NO_GROUP:
            groupCentre = GROUP_CENTRES[target]
            centreBlocked = (
                distanceBetween(groupCentre, centre) < outerRadius + stepSize
            )
            insideGroup = distanceBetween(start, groupCentre) <= leash

            if centreBlocked and insideGroup:
                # - wander through safe space within the current group
                # - reject blocked moves instead of circling the subject
                desired = start

                for attempt in range(16):
                    candidate = wanderCandidate(
                        start, agent, stepSize, step, attempt
                    )

                    if not (
                        0 <= candidate[0] <= BOX
                        and 0 <= candidate[1] <= BOX
                    ):
                        continue

                    if distanceBetween(candidate, groupCentre) > leash:
                        continue

                    if distanceBetween(candidate, centre) < outerRadius:
                        continue

                    if segmentDistance(start, candidate, centre) < avoidRadius:
                        continue

                    desired = candidate
                    break

        # gentle push away in soft avoidance zone
        if avoidRadius < distance < outerRadius:
            pressure = stepSize * (outerRadius - distance)
            pressure /= max(outerRadius - avoidRadius, 1e-9)

            desired = (
                desired[0] + pressure * changeX / distance,
                desired[1] + pressure * changeY / distance,
            )

        agent.x, agent.y = safeMove(
            start,
            desired,
            centre,
            avoidRadius,
            agent.routeSide,
        )

    return agents
