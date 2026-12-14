"""Deterministic episode-level mixing; retry failures without advancing the mix."""
import math
import random


def episode_mode(episode_index, attempt_seed, recording):
    mode=recording.get("demonstration_mode","standard")
    if mode=="standard" or episode_index%2==0:
        return {"demonstration_type":"standard","approach_offset_mm":[0.,0.]}
    if mode!="alternating_approach_corrections":
        raise ValueError(f"Unknown demonstration mode: {mode}")
    low,high=recording["correction_min_mm"],recording["correction_max_mm"]
    if not 0<low<=high<=8:
        raise ValueError("Correction lengths must satisfy 0 < min <= max <= 8 mm")
    rng=random.Random(attempt_seed+7919)
    angle=rng.uniform(-math.pi,math.pi);radius=rng.uniform(low,high)
    return {"demonstration_type":"approach_correction", "approach_offset_mm":[radius*math.cos(angle),radius*math.sin(angle)]}


def mix_counts(count):
    return {"standard":(count+1)//2,"approach_correction":count//2}
