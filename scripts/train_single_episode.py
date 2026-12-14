"""Prepare or run a small memorization diagnostic on an existing demonstration."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--print-command",action="store_true")
    p.add_argument("--config",type=Path,default=ROOT/"configs/single-episode-check.json")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    args=p.parse_args()
    cfg=json.loads(args.config.read_text())
    output=ROOT/"outputs/train"/cfg["output_name"]
    if args.resume:
        checkpoint=output/"checkpoints/last/pretrained_model/train_config.json"
        if not checkpoint.is_file() or not (checkpoint.parent.parent/"training_state").is_dir():
            p.error("Resume requires the complete checkpoint including training_state")
        command=[sys.executable,"-m","lerobot.scripts.lerobot_train",f"--config_path={checkpoint}","--resume=true",f"--steps={cfg['steps']}",f"--save_freq={cfg['save_freq']}"]
        if args.print_command:print(shlex.join(command));return
        subprocess.run(command,cwd=ROOT,check=True);return
    if output.exists():p.error(f"Output already exists: {output}; inspect instead of overwriting")
    command=[sys.executable,"-m","lerobot.scripts.lerobot_train",
        f"--dataset.repo_id={cfg['dataset_repo']}",f"--dataset.episodes={json.dumps(cfg['episodes'])}",
        "--dataset.video_backend=pyav", "--dataset.eval_split=0.0", "--policy.type=act",
        f"--policy.device={args.device}","--policy.push_to_hub=false",
        "--policy.optimizer_lr=0.00001","--policy.optimizer_lr_backbone=0.00001",
        f"--output_dir={output}","--num_workers=4","--log_freq=50",
        "--eval_steps=0","--env_eval_freq=0","--wandb.enable=false"]
    for key in ["steps","batch_size","seed","save_freq"]:command.append(f"--{key}={cfg[key]}")
    for key in ["chunk_size","n_action_steps"]:command.append(f"--policy.{key}={cfg[key]}")
    if args.print_command:print(shlex.join(command));return
    subprocess.run(command,cwd=ROOT,check=True)


if __name__=="__main__":main()
