"""Check workspace constraints and reproducible, genuinely broad sampling."""
import json
from pathlib import Path
import random
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from workspace import sample_starts, valid_start


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.settings = {"x": [0.16, 0.34], "y": [-0.24, 0.24], "radius": [0.20, 0.36], "min_distance": 0.04, "target_clearance": 0.065}
        self.targets = {"mode": "fixed", "positions": [[0.26, 0.12]]}

    def test_exclusions(self):
        for point in [(0.16, 0), (0.34, 0.24), (0.26, 0.12), (0.5, 0)]:
            self.assertFalse(valid_start(point, self.settings, self.targets["positions"]))
        self.assertTrue(valid_start((0.26, -0.12), self.settings, self.targets["positions"]))

    def test_broad_reproducible_sampling(self):
        points = [sample_starts(random.Random(seed), 1, self.settings, self.targets)[0] for seed in range(1000)]
        self.assertEqual(points[19], sample_starts(random.Random(19), 1, self.settings, self.targets)[0])
        self.assertTrue(all(valid_start(p, self.settings, self.targets["positions"]) for p in points))
        self.assertLess(min(p[1] for p in points), -0.23)
        self.assertGreater(max(p[1] for p in points), 0.23)
        self.assertLess(min(p[0] for p in points), 0.17)
        self.assertGreater(max(p[0] for p in points), 0.33)

    def test_impossible_workspace_fails(self):
        self.settings["radius"] = [2, 3]
        with self.assertRaises(RuntimeError):
            sample_starts(random.Random(0), 1, self.settings, self.targets)


if __name__ == "__main__":
    unittest.main()
