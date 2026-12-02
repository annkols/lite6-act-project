"""Shared task settings. Keep the scene version in sync with dataset changes."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = json.loads((ROOT / "configs/task.json").read_text(encoding="utf-8"))
COLORS = tuple(item["name"] for item in SETTINGS["objects"])
if not COLORS or len(set(COLORS)) != len(COLORS):
    raise ValueError("Object names must be nonempty and unique")
if len(SETTINGS["home"]) != 6:
    raise ValueError("Lite6 needs six arm joint angles in home")
