"""CPU unit checks for selected existing deterministic reasoning functions.

New review-package tests, not historical STARK benchmark results.
Run from the repository root: python -m unittest discover -s tests -v
"""
import unittest

from tools.bearing_tool import bearing, bearing_to_cardinal
from tools.temporal_tool import temporal_tool


class TestTemporal(unittest.TestCase):
    def test_precedes(self):
        self.assertEqual(temporal_tool((0, 1), (2, 3), "precedes"), 1)
        self.assertEqual(temporal_tool((0, 2), (1, 3), "precedes"), 0)

    def test_meets(self):
        self.assertEqual(temporal_tool((0, 1), (1, 2), "meets"), 1)

    def test_overlaps(self):
        self.assertEqual(temporal_tool((0, 3), (2, 4), "overlaps_with"), 1)

    def test_contains(self):
        self.assertEqual(temporal_tool((0, 5), (1, 3), "contains"), 1)
        self.assertEqual(temporal_tool((1, 3), (0, 5), "contains"), 0)


class TestBearing(unittest.TestCase):
    def test_cardinal_directions(self):
        self.assertEqual(bearing((0, 0), (0, 1)), 0)
        self.assertEqual(bearing((0, 0), (1, 0)), 90)
        self.assertEqual(bearing((0, 0), (0, -1)), 180)
        self.assertEqual(bearing((0, 0), (-1, 0)), 270)
        self.assertEqual(bearing_to_cardinal(45), "NE")


if __name__ == "__main__":
    unittest.main()
