"""Evaluate the local ACT policy on a predefined set of new simulation seeds."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from policy_execution import resolve_action_steps

ROOT = Path(__file__).resolve().parents[1]


def summarize(rows, planned):
    completed = [row for row in rows if row["status"] == "completed"]
    successes = sum(row["success"] for row in completed)
    return {
        "planned_trials": planned,
        "attempted_trials": len(rows),
        "completed_trials": len(completed),
        "errors": sum(row["status"] == "error" for row in rows),
        "successes": successes,
        "task_failures": len(completed) - successes,
        "success_rate_percent": 100 * successes / len(completed) if completed else None,
        "successful_fraction_of_planned_percent": 100 * successes / planned,
        "complete": len(completed) == planned,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT/"models"/json.loads((ROOT/"configs/task.json").read_text())["model_repo"].split("/")[-1])
    parser.add_argument("--task-config", type=Path, default=ROOT/"configs/task.json")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--start-seed", type=int, default=2000)
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--action-steps", type=int, help="Default: saved model setting")
    parser.add_argument("--timeout", type=float, default=600, help="Maximum wall seconds per trial")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.episodes < 1 or args.seconds <= 0 or args.timeout <= 0:
        parser.error("episodes, seconds and timeout must be positive")
    task_config = args.task_config.resolve()
    task_settings = json.loads(task_config.read_text(encoding="utf-8"))
    model = args.model.resolve()
    weights = model/"model.safetensors"
    if not weights.is_file():
        parser.error(f"Missing model weights: {weights}")
    policy_config = json.loads((model/"config.json").read_text(encoding="utf-8"))
    try:
        args.action_steps = resolve_action_steps(args.action_steps, policy_config["n_action_steps"], policy_config["chunk_size"])
    except ValueError as error:
        parser.error(str(error))
    output = args.output or ROOT/"outputs/eval"/f"batch-{datetime.now():%Y%m%d-%H%M%S}-{time.time_ns()}"
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    seeds = list(range(args.start_seed, args.start_seed + args.episodes))
    settings = {
        "model": str(model), "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "seeds": seeds, "seconds": args.seconds, "action_steps": args.action_steps, "chunk_size": policy_config["chunk_size"],
        "timeout_wall_seconds": args.timeout,
        "task_config": task_settings,
        "success_definition": "Cube lifted and finally on target; arm within 0.03 rad of HOME, all held for 1 simulation second.",
        "scope": "New seeds within the configured start distribution; target and cameras stay fixed.",
    }
    rows = []

    def save():
        summary = {**settings, **summarize(rows, len(seeds)), "trials": rows}
        (output/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        with (output/"results.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["seed", "status", "success", "simulation_seconds", "home_error_rad", "lifted", "finally_placed", "error"])
            writer.writeheader()
            writer.writerows(rows)
        return summary

    save()
    print(f"Results: {output}", flush=True)
    try:
        for index, seed in enumerate(seeds, 1):
            result_file = output/f"seed-{seed}.json"
            command = [sys.executable, str(ROOT/"scripts/rollout.py"), "--model", str(model),
                       "--task-config", str(task_config), "--seed", str(seed), "--seconds", str(args.seconds),
                       "--action-steps", str(args.action_steps), "--headless", "--result-file", str(result_file)]
            print(f"[{index}/{len(seeds)}] seed={seed} ...", flush=True)
            row = dict(seed=seed, status="error", success=False, simulation_seconds=None, home_error_rad=None, lifted=None, finally_placed=None, error="")
            try:
                with (output/f"seed-{seed}.log").open("w", encoding="utf-8") as log:
                    subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                   timeout=args.timeout, check=True)
                result = json.loads(result_file.read_text(encoding="utf-8"))
                if result["seed"] != seed or not isinstance(result["success"], bool):
                    raise ValueError("Invalid rollout result")
                row.update(status="completed", success=result["success"],
                           simulation_seconds=result["simulation_seconds"], home_error_rad=result["home_error_rad"], lifted=all(result["lifted"].values()), finally_placed=all(result["finally_placed"].values()))
            except (subprocess.SubprocessError, OSError, ValueError, KeyError) as error:
                row["error"] = str(error)
            rows.append(row)
            save()
            label = "ERROR" if row["status"] == "error" else "SUCCESS" if row["success"] else "FAIL"
            print(f"  {label}" + (f": {row['error']}" if row["error"] else ""), flush=True)
            if row["status"] == "error":
                print(f"Stopped after a technical error. Inspect seed-{seed}.log before retrying.", flush=True)
                break
    except KeyboardInterrupt:
        print("Interrupted; finished trial results are saved.", flush=True)
    finally:
        summary = save()
        print(f"Successes: {summary['successes']}/{summary['completed_trials']} completed trials; "
              f"planned={len(seeds)}, errors={summary['errors']}", flush=True)
        if summary["success_rate_percent"] is not None:
            print(f"Success rate among completed trials: {summary['success_rate_percent']:.1f}%", flush=True)
        if not summary["complete"]:
            print("INCOMPLETE evaluation: do not report this as the full planned test.", flush=True)
        print(f"Summary: {output/'summary.json'}", flush=True)
    if not summary["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
