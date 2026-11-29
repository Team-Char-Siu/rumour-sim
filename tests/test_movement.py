"""Checks that agents keep a safe distance from the subject."""
import math
import unittest

from movement import safeMove, segmentDistance


class MovementTests(unittest.TestCase):
    def test_move_does_not_cross_the_avoidance_radius(self):
        subject = (50, 50)
        start = (60, 50)
        destination = (40, 50)

        result = safeMove(start, destination, subject, radius=7)

        self.assertGreaterEqual(math.dist(result, subject), 7)
        self.assertGreaterEqual(segmentDistance(start, result, subject), 7)

    def test_agent_inside_radius_is_moved_outside(self):
        subject = (50, 50)

        result = safeMove((50, 50), (51, 50), subject, radius=7)

        self.assertGreaterEqual(math.dist(result, subject), 7)


if __name__ == "__main__":
    unittest.main()
