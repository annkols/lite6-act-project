"""Download model or dataset files explicitly; never embed an HF token in code."""
import argparse
from pathlib import Path
from huggingface_hub import snapshot_download
from task_settings import SETTINGS, RECORDING

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["model", "dataset"])
    p.add_argument("--repo-id", help="Override the example author's HF repository")
    p.add_argument("--revision", help="Optional commit or revision to reproduce")
    p.add_argument("--dest", type=Path)
    args = p.parse_args()
    defaults = {"model": SETTINGS["model_repo"], "dataset": RECORDING["dataset_repo"]}
    repo = args.repo_id or defaults[args.kind]
    folder = "models" if args.kind == "model" else "outputs/datasets"
    dest = args.dest or ROOT / folder / repo.split("/")[-1]
    snapshot_download(repo_id=repo, repo_type=args.kind, revision=args.revision, local_dir=str(dest))
    print(f"Downloaded to {dest.resolve()}")


if __name__ == "__main__":
    main()
