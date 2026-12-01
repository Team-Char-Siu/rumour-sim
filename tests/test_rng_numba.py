"""Checks the compiled hash matches the serial one bit for bit."""
import unittest

from rng import hashFloat, hashIndex
from rng_numba import hashFloatU64, hashIndexU64


class NumbaHashTests(unittest.TestCase):
    def testFloatMatchesSerialVersion(self):
        for seed in (0, 42, 123456789):
            for step in range(5):
                for agent in range(4):
                    for stream in (0, 7, 20):
                        self.assertEqual(
                            hashFloat(seed, step, agent, stream),
                            hashFloatU64(seed, step, agent, stream),
                        )

    def testIndexMatchesSerialVersion(self):
        for count in (1, 4, 17, 100):
            self.assertEqual(
                hashIndex(42, 3, 5, 12, count),
                hashIndexU64(42, 3, 5, 12, count),
            )


if __name__ == "__main__":
    unittest.main()
