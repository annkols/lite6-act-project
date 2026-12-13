"""Record successful complete demonstrations as a private LeRobot dataset."""
import argparse
import json
import logging
from pathlib import Path

import mujoco
import numpy as np
from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets import LeRobotDataset, VideoEncodingManager
from lerobot.datasets.image_writer import image_array_to_pil_image, save_kwargs_for_path

from demo import Demonstrator, COLORS
from task_settings import SETTINGS
from view_scene import SCENE_VERSION

ROOT = Path(__file__).resolve().parents[1]
TASK = SETTINGS["description"]
CAMERAS = ("front", "side")
SIZE = 384
logger = logging.getLogger(__name__)


def _patch_image_writer(dataset: LeRobotDataset) -> None:
    """LeRobot's write_image() logs and swallows I/O errors; missing PNGs then crash save_episode().

    Always mkdir the episode frame dir and raise on failure. Keep image_writer sync (None).
    """
    writer = dataset.writer
    if writer.image_writer is not None:
        writer.stop_image_writer()

    def save_image(image, fpath, compress_level: int = 1) -> None:
        path = Path(fpath)
        path.parent.mkdir(parents=True, exist_ok=True)
        if hasattr(image, "cpu"):
            image = image.cpu().numpy()
        img = image_array_to_pil_image(image)
        img.save(path, **save_kwargs_for_path(path, compress_level))

    writer._save_image = save_image  # type: ignore[method-assign]


def _cleanup_orphan_frame_dirs(dataset: LeRobotDataset) -> None:
    """Remove leftover PNG dirs for the episode index about to be recorded (e.g. after a crash)."""
    episode_index = dataset.num_episodes
    for camera in CAMERAS:
        key = f"observation.images.{camera}"
        img_dir = dataset.writer._get_image_file_dir(episode_index, key)
        if img_dir.is_dir():
            import shutil

            shutil.rmtree(img_dir)
            print(f"Removed incomplete frame dir: {img_dir}", flush=True)


def _episode_frames_ready(dataset: LeRobotDataset) -> bool:
    """True if every buffered video path exists on disk."""
    buf = dataset.writer.episode_buffer
    if not buf or buf.get("size", 0) < 1:
        return False
    for camera in CAMERAS:
        key = f"observation.images.{camera}"
        paths = buf.get(key) or []
        if not paths:
            return False
        missing = [p for p in paths if not Path(p).is_file()]
        if missing:
            print(f"Missing {len(missing)}/{len(paths)} frames for {key} (e.g. {missing[0]})", flush=True)
            return False
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-id", required=True, help="Hugging Face username/dataset")
    p.add_argument("--episodes", type=int, default=1, help="Total successful episodes wanted")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--root", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--push", action="store_true", help="Upload to a PRIVATE Hugging Face dataset at the end")
    args = p.parse_args()
    if args.episodes < 1:
        p.error("--episodes must be positive")
    if len(args.repo_id.split("/")) != 2:
        p.error("--repo-id must be username/dataset")
    root = args.root or ROOT / "outputs/datasets" / args.repo_id.split("/")[1]
    if args.push:
        from huggingface_hub import HfApi

        account = HfApi().whoami()
        print(f"Hugging Face account: {account['name']}", flush=True)
    names = [f"joint{i}.pos" for i in range(1, 7)]
    features = {
        "observation.state": {"dtype": "float32", "shape": (7,), "names": names + ["gripper.opening"]},
        "action": {"dtype": "float32", "shape": (7,), "names": names + ["gripper.force"]},
        **{
            f"observation.images.{camera}": {
                "dtype": "video",
                "shape": (SIZE, SIZE, 3),
                "names": ["height", "width", "channels"],
            }
            for camera in CAMERAS
        },
    }
    # PNG path (streaming_encoding=False) + sync writes + sequential encode avoids
    # LeRobot races seen with streaming temps and parallel multi-camera encoding.
    options = dict(
        repo_id=args.repo_id,
        root=root,
        video_backend="pyav",
        rgb_encoder=RGBEncoderConfig(vcodec="h264", preset="fast"),
        streaming_encoding=False,
        image_writer_threads=0,
        image_writer_processes=0,
    )
    if args.resume:
        manifest_file = root / "collection.json"
        if not manifest_file.exists() or json.loads(manifest_file.read_text()).get("scene_version") != SCENE_VERSION:
            p.error("Dataset was recorded with a different scene. Use a new --repo-id instead of mixing layouts.")
        dataset = LeRobotDataset.resume(**options)
        if dataset.fps != 50 or any(
            dataset.features[k]["shape"] != list(v["shape"]) and tuple(dataset.features[k]["shape"]) != v["shape"]
            for k, v in features.items()
        ):
            raise ValueError("Existing dataset schema is incompatible")
    else:
        if root.exists():
            p.error(f"Dataset directory already exists: {root}. Use --resume to append.")
        dataset = LeRobotDataset.create(fps=50, features=features, robot_type="lite6_sim", **options)
    _patch_image_writer(dataset)
    _cleanup_orphan_frame_dirs(dataset)
    manifest_path = root / "collection.json"
    manifest = (
        json.loads(manifest_path.read_text())
        if manifest_path.exists()
        else {"task": TASK, "scene_version": SCENE_VERSION, "base_seed": args.seed, "next_seed": args.seed, "episodes": []}
    )
    print(
        f"Dataset: {root}; goal: {args.episodes} successful episodes; 50 FPS, two {SIZE}x{SIZE} cameras.",
        flush=True,
    )
    attempts = 0
    with VideoEncodingManager(dataset):
        while dataset.num_episodes < args.episodes and attempts < 3 * args.episodes:
            seed = manifest["next_seed"]
            manifest["next_seed"] += 1
            attempts += 1
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            _cleanup_orphan_frame_dirs(dataset)
            expert = Demonstrator(seed)
            expert.steps_per_tick = 10
            expert.dt = expert.model.opt.timestep * expert.steps_per_tick
            renderer = mujoco.Renderer(expert.model, height=SIZE, width=SIZE)

            def capture(e):
                opening = (
                    e.data.qpos[e.model.joint("gripper_right_finger").qposadr[0]]
                    - e.data.qpos[e.model.joint("gripper_left_finger").qposadr[0]]
                ) / 0.0162
                frame = {
                    "observation.state": np.r_[e.data.qpos[e.qids], np.clip(opening, 0, 1)].astype(np.float32),
                    "action": e.data.ctrl.copy().astype(np.float32),
                    "task": TASK,
                }
                for camera in CAMERAS:
                    renderer.update_scene(e.data, camera=camera)
                    frame[f"observation.images.{camera}"] = renderer.render().copy()
                dataset.add_frame(frame)

            expert.tick_callback = capture
            layout = {
                "starts": {name: expert.data.body(f"cube_{name}").xpos.copy().tolist() for name in COLORS},
                "targets": {name: expert.model.geom(f"target_{name}").pos.copy().tolist() for name in COLORS},
            }
            print(
                f"Attempt seed={seed}; saved={dataset.num_episodes}/{args.episodes}; targets={layout['targets']}",
                flush=True,
            )
            try:
                success = expert.run()
            except RuntimeError as error:
                if not str(error).startswith(("IK failed", "Grasp failed")):
                    raise
                print(f"Discarded: {error}", flush=True)
                success = False
            finally:
                renderer.close()
            if success and not _episode_frames_ready(dataset):
                print("Discarded: incomplete camera frames on disk after successful demo.", flush=True)
                success = False
            if success:
                # Sequential camera encode avoids multi-process rmtree races across cams.
                dataset.save_episode(parallel_encoding=False)
                manifest["episodes"].append(
                    {
                        "episode_index": dataset.num_episodes - 1,
                        "seed": seed,
                        "success": True,
                        "layout": layout,
                    }
                )
                manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
                print(f"SAVED {dataset.num_episodes}/{args.episodes}", flush=True)
            else:
                dataset.clear_episode_buffer()
    if args.push and dataset.num_episodes:
        print("Uploading private dataset to Hugging Face...", flush=True)
        dataset.push_to_hub(private=True, tags=["mujoco", "lite6", "scripted-demonstrations"])
        print(f"https://huggingface.co/datasets/{args.repo_id}", flush=True)
    if dataset.num_episodes < args.episodes:
        raise SystemExit(
            f"Saved only {dataset.num_episodes}/{args.episodes}. Inspect failed attempts before continuing."
        )
    print("Recording complete.", flush=True)


if __name__ == "__main__":
    main()
