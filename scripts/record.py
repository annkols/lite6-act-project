"""Record complete successful single-cube episodes; upload only with --push."""
import argparse
import json
from pathlib import Path
import numpy as np
import mujoco
from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets import LeRobotDataset, VideoEncodingManager
from demo import Demonstrator
from collection_modes import episode_mode, mix_counts
from task_settings import SETTINGS, COLORS, CAMERAS, RECORDING, FPS, IMAGE_SIZE, TASK_SIGNATURE
from view_scene import SCENE_VERSION

ROOT = Path(__file__).resolve().parents[1]
TASK = SETTINGS["description"]


def feature_schema():
    names = [f"joint{i}.pos" for i in range(1,7)]
    return {
        "observation.state": {"dtype":"float32", "shape":(7,), "names":names+["gripper.opening"]},
        "action": {"dtype":"float32", "shape":(7,), "names":names+["gripper.force"]},
        **{f"observation.images.{c}": {"dtype":"video", "shape":(IMAGE_SIZE,IMAGE_SIZE,3), "names":["height","width","channels"]} for c in CAMERAS},
    }


def capture_frame(expert, renderer):
    left = expert.model.joint("gripper_left_finger").qposadr[0]
    right = expert.model.joint("gripper_right_finger").qposadr[0]
    opening = np.clip((expert.data.qpos[right]-expert.data.qpos[left])/0.0162,0,1)
    frame = {"observation.state":np.r_[expert.data.qpos[expert.qids],opening].astype(np.float32),
             "action":expert.data.ctrl.copy().astype(np.float32), "task":TASK}
    for camera in CAMERAS:
        renderer.update_scene(expert.data,camera=camera)
        frame[f"observation.images.{camera}"] = renderer.render().copy()
    return frame


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-id", default=RECORDING["dataset_repo"])
    p.add_argument("--episodes", type=int, default=RECORDING["episodes"], help="Total successful episodes wanted")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--root", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--push", action="store_true", help="Upload a private dataset after recording")
    p.add_argument("--dry-run", action="store_true", help="Show settings without creating a dataset or recording")
    args = p.parse_args()
    if args.episodes < 1:
        p.error("--episodes must be positive")
    if len(args.repo_id.split("/")) != 2 or not all(args.repo_id.split("/")):
        p.error("--repo-id must be username/dataset")
    root = (args.root or ROOT/"outputs/datasets"/args.repo_id.split("/")[-1]).resolve()
    features = feature_schema()
    mixed = RECORDING.get("demonstration_mode") == "alternating_approach_corrections"
    if mixed and args.episodes % 2:
        p.error("Mixed collection needs an even episode count to keep equal successful groups")
    episode_mode(1,args.seed,RECORDING)
    if args.dry_run:
        print(json.dumps({"repo_id":args.repo_id,"root":str(root),"episodes":args.episodes,
                          "fps":FPS,"cameras":CAMERAS,"image_size":IMAGE_SIZE,
                          "fixed_targets":SETTINGS["targets"],"task_signature":TASK_SIGNATURE,
                          "push":args.push,"features":features,"demonstration_counts":mix_counts(args.episodes) if mixed else {"standard":args.episodes}},indent=2))
        return
    manifest_path = root/"collection.json"
    if args.resume:
        if not manifest_path.is_file():
            p.error("Collection manifest missing; cannot safely resume this dataset")
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("scene_version") != SCENE_VERSION or manifest.get("task_signature") != TASK_SIGNATURE:
            p.error("Scene or camera configuration differs. Use a new dataset name.")
    else:
        if root.exists():
            p.error(f"Dataset directory already exists: {root}. Use --resume or a new name.")
        manifest = {"task":TASK,"scene_version":SCENE_VERSION,"task_signature":TASK_SIGNATURE,
                    "configuration":SETTINGS,"base_seed":args.seed,"next_seed":args.seed,"episodes":[]}
    if args.push:
        from huggingface_hub import HfApi
        print(f"Hugging Face account: {HfApi().whoami()['name']}",flush=True)
    options = dict(repo_id=args.repo_id,root=root,video_backend="pyav",
                   rgb_encoder=RGBEncoderConfig(vcodec="h264",preset="fast"),streaming_encoding=True)
    if args.resume:
        # Validate before opening a writable dataset.
        info=json.loads((root/"meta/info.json").read_text())
        actual_cameras={key for key,v in info["features"].items() if v["dtype"]=="video"}
        expected_cameras={key for key,v in features.items() if v["dtype"]=="video"}
        if info["fps"] != FPS or actual_cameras != expected_cameras or any(tuple(info["features"].get(k,{}).get("shape",[])) != tuple(v["shape"]) for k,v in features.items()):
            p.error("Existing dataset schema is incompatible")
        if info["total_episodes"] != len(manifest["episodes"]):
            p.error("Episode metadata and collection manifest disagree; inspect before resuming")
        for index,episode in enumerate(manifest["episodes"]):
            expected=episode_mode(index,episode["seed"],RECORDING)
            if mixed and any(episode.get(key)!=value for key,value in expected.items()):
                p.error("Existing episode mix metadata differs; cannot safely resume")
        dataset=LeRobotDataset.resume(**options)
    else:
        dataset=LeRobotDataset.create(fps=FPS,features=features,robot_type="lite6_sim",**options)
    print(f"Dataset: {root}; goal={args.episodes}; {FPS} FPS; cameras={CAMERAS}.",flush=True)
    attempts=0
    with VideoEncodingManager(dataset):
        while dataset.num_episodes < args.episodes and attempts < 3*args.episodes:
            seed=manifest["next_seed"]
            manifest["next_seed"]+=1
            attempts+=1
            manifest_path.write_text(json.dumps(manifest,indent=2),encoding="utf-8")
            mode=episode_mode(dataset.num_episodes,seed,RECORDING)
            offset=np.asarray(mode["approach_offset_mm"])/1000 if mode["demonstration_type"]=="approach_correction" else None
            expert=Demonstrator(seed,approach_offset=offset)
            renderer=mujoco.Renderer(expert.model,height=IMAGE_SIZE,width=IMAGE_SIZE)
            episode_frames=0
            def capture(e):
                nonlocal episode_frames
                dataset.add_frame(capture_frame(e,renderer))
                episode_frames+=1
            expert.tick_callback=capture
            layout={"starts":{c:expert.data.body(f"cube_{c}").xpos.copy().tolist() for c in COLORS},
                    "targets":{c:expert.model.geom(f"target_{c}").pos.copy().tolist() for c in COLORS}}
            print(f"Attempt seed={seed}; type={mode['demonstration_type']}; offset_mm={mode['approach_offset_mm']}; saved={dataset.num_episodes}/{args.episodes}",flush=True)
            failure_reason=""
            try:
                success=expert.run()
            except RuntimeError as error:
                if not str(error).startswith(("IK failed","Grasp failed")):
                    raise
                failure_reason=str(error)
                print(f"Discarded: {error}",flush=True)
                success=False
            finally:
                renderer.close()
            manifest.setdefault("attempts",[]).append({"seed":seed,"success":bool(success),"layout":layout,"error":failure_reason,**mode})
            manifest_path.write_text(json.dumps(manifest,indent=2),encoding="utf-8")
            if success:
                dataset.save_episode()
                manifest["episodes"].append({"episode_index":dataset.num_episodes-1,"seed":seed,
                    "success":True,"frames":episode_frames,"layout":layout,**mode})
                manifest_path.write_text(json.dumps(manifest,indent=2),encoding="utf-8")
                print(f"SAVED {dataset.num_episodes}/{args.episodes}",flush=True)
            else:
                dataset.clear_episode_buffer()
    if dataset.num_episodes>=2:
        from training_plan import dataset_plan
        settings=json.loads((ROOT/"configs/training.json").read_text())
        plan=dataset_plan(root,settings["batch_size"],settings["min_epochs"],settings["eval_split"])
        if mixed:
            for label,key in [("train","train_episode_indexes"),("validation","validation_episode_indexes")]:
                counts={name:sum(manifest["episodes"][i]["demonstration_type"]==name for i in plan[key]) for name in ("standard","approach_correction")}
                plan[label+"_demonstration_counts"]=counts
            print("Mix:",plan["train_demonstration_counts"],plan["validation_demonstration_counts"],flush=True)
        plan["planned_steps"]=max(settings.get("steps",0),plan["minimum_steps"])
        (root/"training_plan.json").write_text(json.dumps(plan,indent=2),encoding="utf-8")
        print(f"Training plan: {plan['training_episodes']} train / {plan['validation_episodes']} validation; at least {plan['minimum_steps']} steps for {plan['min_epochs']} epochs.",flush=True)
    if args.push and dataset.num_episodes:
        print("Uploading private dataset...",flush=True)
        dataset.push_to_hub(private=True,tags=["mujoco","lite6","single-cube","scripted-demonstrations"])
        print(f"https://huggingface.co/datasets/{args.repo_id}",flush=True)
    if dataset.num_episodes<args.episodes:
        raise SystemExit(f"Saved only {dataset.num_episodes}/{args.episodes}; inspect failed attempts.")
    print("Recording complete.",flush=True)


if __name__ == "__main__":
    main()
