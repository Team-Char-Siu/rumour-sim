"""Deterministic random numbers for the rumour simulation.

Every decision point owns one stream number, so adding a new decision later
does not shift the numbers used by the existing ones.
"""

MASK = 0xFFFFFFFFFFFFFFFF

# One id per place that needs a random number.
STREAM_GROUP = 0
STREAM_GULLIBILITY = 1
STREAM_INTEREST = 2
STREAM_OPENNESS = 3
STREAM_LOYALTY = 4
STREAM_POINT_X = 5
STREAM_POINT_Y = 6
STREAM_HEAR_RUMOUR = 7
STREAM_HEAR_CORRECTION = 8
STREAM_BOTH = 9
STREAM_SUBJECT_DENY = 10
STREAM_SHARE = 11
STREAM_PICK_SOURCE = 12
STREAM_BREAKUP = 13
STREAM_AVOID = 14
STREAM_WALK_X = 15
STREAM_WALK_Y = 16
STREAM_TRAVEL = 17
STREAM_TRAVEL_GROUP = 18
STREAM_WANDER_X = 19
STREAM_WANDER_Y = 20
STREAM_SEED_SPREADERS = 21
STREAM_SEED_CORRECTORS = 22
STREAM_PICK_SUBJECT = 23
STREAM_SUBJECT_FRIENDS = 24

# - keeps the probes of one stream apart from the probes of the next one
PROBE_SPACING = 1000003


def _mix(value):
    """SplitMix64 finaliser: scramble the bits of a 64-bit integer."""
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK
    return value ^ (value >> 31)


def hashFloat(seed, step, agentId, stream):
    """Return a float in [0, 1) decided only by the four arguments."""
    value = (int(seed) + 0x9E3779B97F4A7C15) & MASK
    value = (value ^ ((int(step) * 0xBF58476D1CE4E5B9) & MASK)) & MASK
    value = _mix(value)
    value = (value ^ ((int(agentId) * 0xD6E8FEB86659FD93) & MASK)) & MASK
    value = _mix(value)
    value = (value ^ ((int(stream) * 0x2545F4914F6CDD1D) & MASK)) & MASK
    value = _mix(value)
    return (value >> 11) / 9007199254740992.0


def hashIndex(seed, step, agentId, stream, count):
    """Return an integer in [0, count)."""
    return int(hashFloat(seed, step, agentId, stream) * count)


def hashUniform(seed, step, agentId, stream, low, high):
    """Return a float in [low, high)."""
    return low + hashFloat(seed, step, agentId, stream) * (high - low)


def hashProbe(seed, step, agentId, stream, probe):
    """Return the value of the probe-th draw of one decision."""
    return hashFloat(seed, step, agentId, stream * PROBE_SPACING + probe)


def hashPickMany(seed, step, agentId, stream, count, howMany):
    """Return distinct positions from range(count), in a fixed order."""
    if count <= 0 or howMany <= 0:
        return []

    # - each position gets its own probe, so the order is a pure function
    order = sorted(
        range(count),
        key=lambda j: hashProbe(seed, step, agentId, stream, j),
    )

    return order[:min(howMany, count)]
