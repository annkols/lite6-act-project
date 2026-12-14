"""Compute complete training passes from episode lengths, with held-out episodes."""
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def plan_from_rows(rows, batch_size=16, min_epochs=5, eval_split=0.1):
    if batch_size < 1 or min_epochs <= 0 or not 0 <= eval_split < 1:
        raise ValueError("Invalid batch size, epoch count or validation split")
    rows = sorted(rows, key=lambda row: int(row["episode_index"]))
    if not rows or len({int(row["episode_index"]) for row in rows}) != len(rows):
        raise ValueError("Episode metadata must be nonempty and have unique indexes")
    groups = {}
    for row in rows:
        if int(row["length"]) < 1:
            raise ValueError("Episode length must be positive")
        tasks = row.get("tasks", [])
        key = str(tasks[0]) if tasks is not None and len(tasks) else ""
        groups.setdefault(key, []).append(row)
    train, validation = [], []
    # Match LeRobot 0.6.1: last ceil(N * eval_split) episodes of each task.
    for group in groups.values():
        held_out = math.ceil(len(group)*eval_split)
        split = len(group)-held_out
        train.extend(group[:split])
        validation.extend(group[split:])
    if not train:
        raise ValueError("Not enough episodes for this validation split")
    train_frames = sum(int(row["length"]) for row in train)
    steps_per_epoch = math.ceil(train_frames/batch_size)
    steps = math.ceil(min_epochs*steps_per_epoch)
    return {
        "total_episodes": len(rows), "training_episodes": len(train),
        "validation_episodes": len(validation),
        "total_frames": sum(int(row["length"]) for row in rows),
        "training_frames": train_frames, "batch_size": batch_size,
        "min_epochs": min_epochs, "eval_split": eval_split,
        "steps_per_epoch": steps_per_epoch, "minimum_steps": steps,
        "train_episode_indexes": [int(row["episode_index"]) for row in train],
        "validation_episode_indexes": [int(row["episode_index"]) for row in validation],
        "assumption": "Single training process, ACT without dropping end frames, drop_last=False",
    }


def dataset_plan(root, batch_size=16, min_epochs=5, eval_split=0.1):
    import pandas as pd
    root = Path(root)
    paths = sorted((root/"meta/episodes").rglob("*.parquet"))
    if not paths:
        raise ValueError(f"Episode metadata is missing in {root}; record or download the dataset first")
    table = pd.concat([pd.read_parquet(p, columns=["episode_index", "length", "tasks"]) for p in paths], ignore_index=True)
    return plan_from_rows(table.to_dict("records"), batch_size, min_epochs, eval_split)


def main():
    from task_settings import RECORDING
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT/"outputs/datasets"/RECORDING["dataset_repo"].split("/")[-1])
    args = p.parse_args()
    settings = json.loads((ROOT/"configs/training.json").read_text())
    plan = dataset_plan(args.root, settings["batch_size"], settings["min_epochs"], settings["eval_split"])
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
