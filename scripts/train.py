"""Train ACT for at least the configured number of complete dataset passes."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
from task_settings import RECORDING, TASK_SIGNATURE
from training_plan import dataset_plan

ROOT = Path(__file__).resolve().parents[1]


def training_command(args, settings):
    batch = args.batch_size if args.batch_size is not None else settings["batch_size"]
    epochs = args.min_epochs if args.min_epochs is not None else settings["min_epochs"]
    if epochs < settings["min_epochs"]:
        raise ValueError(f"This task requires at least {settings['min_epochs']} epochs")
    manifest_path = args.dataset_root / "collection.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("task_signature") != TASK_SIGNATURE:
            raise ValueError("Dataset was collected with a different task/camera configuration")
    plan = dataset_plan(args.dataset_root, batch, epochs, settings["eval_split"])
    steps = args.steps if args.steps is not None else max(settings.get("steps", 0), plan["minimum_steps"])
    if steps < plan["minimum_steps"]:
        raise ValueError(f"At least {plan['minimum_steps']} steps are needed for {epochs} epochs, not {steps}")
    if args.resume:
        checkpoint = args.output / "checkpoints/last/pretrained_model/train_config.json"
        if not checkpoint.is_file() or not (checkpoint.parent.parent / "training_state").is_dir():
            raise ValueError(f"A complete local training checkpoint is required: {checkpoint.parent.parent}")
        saved = json.loads(checkpoint.read_text())
        if saved["batch_size"] != batch or saved["dataset"]["repo_id"] != args.dataset_repo:
            raise ValueError("Resume must keep the original batch size and dataset to count epochs correctly")
        command = [sys.executable,"-m","lerobot.scripts.lerobot_train",
                   f"--config_path={checkpoint}","--resume=true",f"--steps={steps}"]
    else:
        if args.output.exists():
            raise ValueError(f"Output already exists: {args.output}. Choose --output or use --resume.")
        command = [sys.executable,"-m","lerobot.scripts.lerobot_train",
                   f"--dataset.repo_id={args.dataset_repo}",f"--dataset.root={args.dataset_root}",
                   f"--dataset.video_backend={settings['video_backend']}",
                   f"--dataset.eval_split={settings['eval_split']}",
                   f"--policy.type={settings['policy_type']}",
                   f"--policy.chunk_size={settings['chunk_size']}",
                   f"--policy.n_action_steps={settings['n_action_steps']}",
                   f"--policy.optimizer_lr={settings['learning_rate']}",
                   f"--policy.optimizer_lr_backbone={settings['learning_rate']}",
                   f"--policy.optimizer_weight_decay={settings['weight_decay']}",
                   f"--seed={settings['seed']}",f"--steps={steps}",f"--batch_size={batch}",
                   f"--save_freq={settings['save_freq']}",f"--num_workers={settings['num_workers']}",
                   f"--log_freq={settings['log_freq']}",f"--eval_steps={settings['eval_steps']}",
                   f"--max_eval_samples={settings['max_eval_samples']}",
                   "--env_eval_freq=0","--wandb.enable=false"]
    command.extend([f"--policy.device={args.device}",f"--output_dir={args.output}",
                    f"--policy.push_to_hub={str(args.push).lower()}","--policy.private=true"])
    if args.model_repo:
        command.append(f"--policy.repo_id={args.model_repo}")
    print(f"Plan: {plan['training_episodes']} training + {plan['validation_episodes']} validation episodes; "
          f"{plan['training_frames']} training frames; {plan['steps_per_epoch']} steps/epoch; "
          f"{steps} steps >= {epochs} epochs.",flush=True)
    return command


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-repo",default=RECORDING["dataset_repo"])
    parser.add_argument("--dataset-root",type=Path)
    parser.add_argument("--config",type=Path,default=ROOT/"configs/training.json")
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    parser.add_argument("--steps",type=int)
    parser.add_argument("--min-epochs",type=float)
    parser.add_argument("--batch-size",type=int)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--model-repo")
    parser.add_argument("--push",action="store_true")
    parser.add_argument("--print-command",action="store_true")
    args=parser.parse_args()
    if args.push and not args.model_repo:
        parser.error("--push requires --model-repo")
    if args.steps is not None and args.steps<1 or args.batch_size is not None and args.batch_size<1:
        parser.error("steps and batch size must be positive")
    settings=json.loads(args.config.read_text())
    args.output=(args.output or ROOT/"outputs/train"/settings["output_name"]).resolve()
    args.dataset_root=(args.dataset_root or ROOT/"outputs/datasets"/args.dataset_repo.split("/")[-1]).resolve()
    try:
        command=training_command(args,settings)
    except ValueError as error:
        parser.error(str(error))
    if args.print_command:
        print(shlex.join(command))
        return
    subprocess.run(command,cwd=ROOT,check=True)


if __name__ == "__main__":
    main()
