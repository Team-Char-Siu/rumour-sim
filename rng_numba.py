"""Numba version of the deterministic random numbers.

The serial version uses Python integers, which cannot be compiled. This file
does the same arithmetic with np.uint64, where wraparound at 2**64 plays the
role of the mask the serial version applies by hand. Both give bit-identical
values, which `tests/test_rng_numba.py` checks.

Only the parallel simulation imports this file, so the serial version runs
without numba installed.
"""
import numpy as np
from numba import njit

C_SEED = np.uint64(0x9E3779B97F4A7C15)
C_STEP = np.uint64(0xBF58476D1CE4E5B9)
C_AGENT = np.uint64(0xD6E8FEB86659FD93)
C_STREAM = np.uint64(0x2545F4914F6CDD1D)
C_MIX_A = np.uint64(0xBF58476D1CE4E5B9)
C_MIX_B = np.uint64(0x94D049BB133111EB)

TWO_POW_53 = 9007199254740992.0


@njit(cache=True)
def mixU64(value):
    """SplitMix64 finaliser for 64-bit unsigned integers."""
    value = (value ^ (value >> np.uint64(30))) * C_MIX_A
    value = (value ^ (value >> np.uint64(27))) * C_MIX_B
    return value ^ (value >> np.uint64(31))


@njit(cache=True)
def hashFloatU64(seed, step, agentId, stream):
    """Return the same value as rng.hashFloat."""
    value = np.uint64(seed) + C_SEED
    value = value ^ (np.uint64(step) * C_STEP)
    value = mixU64(value)
    value = value ^ (np.uint64(agentId) * C_AGENT)
    value = mixU64(value)
    value = value ^ (np.uint64(stream) * C_STREAM)
    value = mixU64(value)
    return np.float64(value >> np.uint64(11)) / TWO_POW_53


@njit(cache=True)
def hashIndexU64(seed, step, agentId, stream, count):
    """Return the same value as rng.hashIndex."""
    return int(hashFloatU64(seed, step, agentId, stream) * count)
