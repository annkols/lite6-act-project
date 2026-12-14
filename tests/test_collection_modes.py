import math
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from collection_modes import episode_mode,mix_counts

class MixTests(unittest.TestCase):
    cfg={"demonstration_mode":"alternating_approach_corrections","correction_min_mm":3,"correction_max_mm":8}
    def test_split_has_both_types(self):
        modes=[episode_mode(i,i,self.cfg)["demonstration_type"] for i in range(150)]
        self.assertEqual(modes[:120].count("standard"),60)
        self.assertEqual(modes[120:].count("approach_correction"),15)
        self.assertEqual(mix_counts(150),{"standard":75,"approach_correction":75})
    def test_retries_keep_type_and_resume_reproduces_offset(self):
        self.assertEqual(episode_mode(1,6,self.cfg)["demonstration_type"],episode_mode(1,7,self.cfg)["demonstration_type"])
        self.assertEqual(episode_mode(17,100,self.cfg),episode_mode(17,100,self.cfg))
        for seed in range(100):
            value=episode_mode(1,seed,self.cfg)
            self.assertTrue(3<=math.hypot(*value["approach_offset_mm"])<=8)
    def test_old_configuration_remains_standard(self):
        self.assertEqual(episode_mode(1,10,{})["demonstration_type"],"standard")
