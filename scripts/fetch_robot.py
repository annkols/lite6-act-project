"""Download the pinned Menagerie model. Requires Git, not Bash."""
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def git(*args):
    return subprocess.run(["git", *map(str, args)], check=True, text=True, capture_output=True).stdout.strip()


def main():
    cfg = json.loads((ROOT / "configs/robot_source.json").read_text(encoding="utf-8"))
    dest = ROOT / "assets/menagerie"
    expected = dest / cfg["model_directory"] / cfg["model_file"]
    if dest.exists():
        head = git("-C", dest, "rev-parse", "HEAD")
        if head == cfg["revision"] and expected.is_file():
            print(f"Robot already available: {expected}")
            return
        raise SystemExit("Existing assets/menagerie differs from the pinned model. Preserve any edits before using a fresh checkout.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading the pinned Lite6 model...", flush=True)
    git("clone", "--filter=blob:none", "--no-checkout", "--depth", "1", cfg["repository"], dest)
    git("-C", dest, "sparse-checkout", "set", cfg["model_directory"])
    git("-C", dest, "fetch", "--depth", "1", "origin", cfg["revision"])
    git("-C", dest, "checkout", "--detach", cfg["revision"])
    if not expected.is_file():
        raise SystemExit(f"Model not found after download: {expected}")
    print(f"Robot ready: {expected}")


if __name__ == "__main__":
    main()
