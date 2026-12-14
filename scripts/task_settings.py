"""Shared scene, observation and recording settings."""
import os
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(os.environ.get("LITE6_TASK_CONFIG", str(ROOT / "configs/task.json"))).resolve()
SETTINGS = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
COLORS = tuple(item["name"] for item in SETTINGS["objects"])
CAMERAS = tuple(camera["name"] for camera in SETTINGS["cameras"])
RECORDING = SETTINGS["recording"]
FPS = RECORDING["fps"]
IMAGE_SIZE = RECORDING["image_size"]
TASK_SIGNATURE = hashlib.sha256(json.dumps(SETTINGS, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
if not COLORS or len(set(COLORS)) != len(COLORS):
    raise ValueError("Object names must be nonempty and unique")
if not CAMERAS or len(set(CAMERAS)) != len(CAMERAS):
    raise ValueError("Camera names must be nonempty and unique")
if len(SETTINGS["home"]) != 6:
    raise ValueError("Lite6 needs six arm joint angles in home")
if FPS <= 0 or IMAGE_SIZE <= 0:
    raise ValueError("FPS and image size must be positive")
if SETTINGS["targets"].get("mode") == "fixed":
    positions = SETTINGS["targets"]["positions"]
    if len(positions) != len(COLORS) or any(len(p) != 2 or not all(math.isfinite(x) for x in p) for p in positions):
        raise ValueError("Provide one finite XY fixed target per object")
