"""Verify epoch accounting and episode-level holdout without training a model."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from training_plan import plan_from_rows


class TrainingPlanTests(unittest.TestCase):
    def test_one_hundred_complete_episodes(self):
        rows=[{"episode_index":i,"length":1054,"tasks":["pick"]} for i in range(100)]
        p=plan_from_rows(rows)
        self.assertEqual(p["training_episodes"],90)
        self.assertEqual(p["validation_episodes"],10)
        self.assertEqual(p["training_frames"],94860)
        self.assertEqual(p["steps_per_epoch"],5929)
        self.assertEqual(p["minimum_steps"],29645)
        self.assertEqual(p["validation_episode_indexes"],list(range(90,100)))

    def test_variable_lengths_are_not_estimated_from_total_fraction(self):
        rows=[{"episode_index":i,"length":i+1,"tasks":["pick"]} for i in range(10)]
        p=plan_from_rows(rows)
        self.assertEqual(p["training_frames"],45)
        self.assertEqual(p["minimum_steps"],15)

    def test_each_task_has_separate_holdout(self):
        rows=[{"episode_index":i,"length":10 if i<5 else 20,"tasks":["A" if i<5 else "B"]} for i in range(10)]
        p=plan_from_rows(rows)
        self.assertEqual(p["validation_episode_indexes"],[4,9])
        self.assertEqual(p["training_frames"],120)
        self.assertEqual(p["minimum_steps"],40)

    def test_duplicate_episode_indexes_are_rejected(self):
        with self.assertRaises(ValueError):
            plan_from_rows([{"episode_index":0,"length":10},{"episode_index":0,"length":10}])

    def test_empty_training_split_is_rejected(self):
        with self.assertRaises(ValueError):
            plan_from_rows([{"episode_index":0,"length":10}])


if __name__ == "__main__":
    unittest.main()
