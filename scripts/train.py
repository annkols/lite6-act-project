"""Train ACT in the current Python environment; uploading is opt-in."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def training_command(args, settings):
    if args.resume:
        checkpoint = args.output / "checkpoints/last/pretrained_model/train_config.json"
        if not checkpoint.is_file() or not (checkpoint.parent.parent / "training_state").is_dir():
            raise ValueError(f"A complete local training checkpoint is required: {checkpoint.parent.parent}")
        command = [sys.executable, "-m", "lerobot.scripts.lerobot_train",
                   f"--config_path={checkpoint}", "--resume=true"]
        if args.steps is not None:
            command.append(f"--steps={args.steps}")
        if args.batch_size is not None:
            command.append(f"--batch_size={args.batch_size}")
    else:
        if args.output.exists():
            raise ValueError(f"Output already exists: {args.output}. Choose --output or use --resume.")
        steps = args.steps if args.steps is not None else settings["steps"]
        batch = args.batch_size if args.batch_size is not None else settings["batch_size"]
        command = [sys.executable, "-m", "lerobot.scripts.lerobot_train",
                   f"--dataset.repo_id={args.dataset_repo}",
                   f"--dataset.video_backend={settings['video_backend']}",
                   f"--dataset.eval_split={settings['eval_split']}",
                   f"--policy.type={settings['policy_type']}",
                   f"--policy.chunk_size={settings['chunk_size']}",
                   f"--policy.n_action_steps={settings['n_action_steps']}",
                   f"--policy.optimizer_lr={settings['learning_rate']}",
                   f"--policy.optimizer_lr_backbone={settings['learning_rate']}",
                   f"--policy.optimizer_weight_decay={settings['weight_decay']}",
                   f"--seed={settings['seed']}", f"--steps={steps}", f"--batch_size={batch}",
                   f"--save_freq={settings['save_freq']}", f"--num_workers={settings['num_workers']}",
                   f"--log_freq={settings['log_freq']}", f"--eval_steps={settings['eval_steps']}",
                   f"--max_eval_samples={settings['max_eval_samples']}",
                   "--env_eval_freq=0", "--wandb.enable=false"]
    command.extend([f"--policy.device={args.device}", f"--output_dir={args.output}",
                    f"--policy.push_to_hub={str(args.push).lower()}", "--policy.private=true"])
    if args.model_repo:
        command.append(f"--policy.repo_id={args.model_repo}")
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-repo", required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/training.json")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/train/act-lite6")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--model-repo")
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--print-command", action="store_true")
    args = parser.parse_args()
    if args.push and not args.model_repo:
        parser.error("--push requires --model-repo")
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be positive")
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    args.output = args.output.resolve()
    try:
        command = training_command(args, settings)
    except ValueError as error:
        parser.error(str(error))
    if args.print_command:
        print(shlex.join(command))
        return
    # Launch only after explicit invocation of this script without --print-command.
    subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
