"""Inspect exact camera inputs and compare ACT with the scripted reference (diagnostics only)."""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
import mujoco
from PIL import Image, ImageDraw
from demo import Demonstrator
from task_settings import SETTINGS, CAMERAS, IMAGE_SIZE, FPS
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=200)
    parser.add_argument("--model", type=Path, default=ROOT/"models"/SETTINGS["model_repo"].split("/")[-1])
    args = parser.parse_args()
    output = ROOT/"outputs/diagnostics"/f"seed-{args.seed}-{time.time_ns()}"
    output.mkdir(parents=True)
    torch.set_num_threads(4)
    config = ACTConfig.from_pretrained(str(args.model.resolve()), local_files_only=True)
    config.device = "cpu"
    config.pretrained_backbone_weights = None
    policy = ACTPolicy.from_pretrained(str(args.model.resolve()), config=config, local_files_only=True, strict=True)
    policy.eval()
    pre, post = make_pre_post_processors(config, pretrained_path=str(args.model.resolve()),
        preprocessor_overrides={"device_processor":{"device":"cpu"}},
        postprocessor_overrides={"device_processor":{"device":"cpu"}})
    requested = [0, 100, 200, 300, 400, 500, 600, 700, 800, 900]
    pictures = {}
    boxes = {}
    actions = []
    predictions = {}
    reference_tips = []
    teacher = Demonstrator(args.seed)
    renderer = mujoco.Renderer(teacher.model, height=IMAGE_SIZE, width=IMAGE_SIZE)

    def observe(e, label, tick):
        left = e.model.joint("gripper_left_finger").qposadr[0]
        right = e.model.joint("gripper_right_finger").qposadr[0]
        opening = np.clip((e.data.qpos[right]-e.data.qpos[left])/0.0162,0,1)
        obs = {"observation.state":torch.from_numpy(np.r_[e.data.qpos[e.qids],opening].astype(np.float32))}
        frames = []
        for camera in CAMERAS:
            renderer.update_scene(e.data, camera=camera)
            pixels = renderer.render().copy()
            obs[f"observation.images.{camera}"] = torch.from_numpy(pixels).permute(2,0,1).float()/255
            frames.append(Image.fromarray(pixels))
            if tick == 0:
                renderer.enable_segmentation_rendering()
                segmentation = renderer.render().copy()
                renderer.disable_segmentation_rendering()
                mask = (segmentation[:,:,0] == e.model.geom("cube_red").id) & (segmentation[:,:,1] == int(mujoco.mjtObj.mjOBJ_GEOM))
                y,x = np.where(mask)
                boxes[camera] = {"visible_pixels":len(x), "bbox_xyxy": [int(x.min()),int(y.min()),int(x.max()),int(y.max())] if len(x) else None}
        pictures[(label,tick)] = frames
        return obs

    def capture(e):
        tick = len(actions)
        actions.append(e.data.ctrl.copy())
        reference_tips.append(e.data.site_xpos[e.site].copy())
        if tick in requested:
            obs = observe(e,"expert",tick)
            with torch.inference_mode():
                predicted = policy.predict_action_chunk(pre(obs))
                predictions[tick] = np.stack([post(predicted[:,i]).squeeze(0).cpu().numpy() for i in range(predicted.shape[1])])
    teacher.tick_callback = capture
    teacher_success = teacher.run()
    renderer.close()
    actions = np.asarray(actions)
    comparisons = []
    for tick,predicted in predictions.items():
        count = min(len(predicted),len(actions)-tick)
        error = predicted[:count]-actions[tick:tick+count]
        comparisons.append({"time_s":tick/FPS,"arm_mae_degrees":float(np.abs(error[:,:6]).mean()*180/np.pi),
            "gripper_force_mae":float(np.abs(error[:,6]).mean()),
            "predicted_first_action":predicted[0].tolist(),"expert_first_action":actions[tick].tolist()})

    # Separate free-running policy; expert coordinates/actions are never passed to it.
    robot = Demonstrator(args.seed)
    renderer = mujoco.Renderer(robot.model,height=IMAGE_SIZE,width=IMAGE_SIZE)
    policy.reset()
    tips = []
    for tick in range(len(actions)):
        if tick%config.n_action_steps == 0:
            batch = pre(observe(robot,"policy",tick))
        with torch.inference_mode():
            action = post(policy.select_action(batch)).squeeze(0).cpu().numpy()
        tips.append(robot.data.site_xpos[robot.site].copy())
        robot.data.ctrl[:] = np.clip(action,robot.model.actuator_ctrlrange[:,0],robot.model.actuator_ctrlrange[:,1])
        robot.tick()
    renderer.close()

    # Keep raw images; magnification is explicitly nearest-neighbour and adds no detail.
    for (label,tick),frames in pictures.items():
        if tick not in requested: continue
        for camera,frame in zip(CAMERAS,frames):
            frame.save(output/f"{label}-{tick:04d}-{camera}.png")
    panel = Image.new("RGB",(3*256,2*288),"white")
    draw = ImageDraw.Draw(panel)
    for col,camera in enumerate(CAMERAS):
        frame = pictures[("expert",0)][col]
        panel.paste(frame.resize((256,256)),(col*256,32))
        draw.text((col*256+5,5),f"{camera}: {IMAGE_SIZE}x{IMAGE_SIZE} RGB scaled",fill="black")
        bbox = boxes[camera]["bbox_xyxy"]
        if bbox:
            x0,y0,x1,y1=bbox
            cx,cy=(x0+x1)//2,(y0+y1)//2
            crop = frame.crop((cx-16,cy-16,cx+16,cy+16)).resize((256,256),Image.Resampling.NEAREST)
            panel.paste(crop,(col*256,320))
            draw.text((col*256+5,293),f"8x crop; cube {x1-x0+1}x{y1-y0+1}px ({boxes[camera]['visible_pixels']} px)",fill="black")
    panel.save(output/"camera-inputs.png")
    panel = Image.new("RGB",(3*256,6*280),"white")
    draw = ImageDraw.Draw(panel)
    for row,(label,tick) in enumerate([(label,t) for t in (200,300,400) for label in ("expert","policy")]):
        for col,camera in enumerate(CAMERAS):
            panel.paste(pictures[(label,tick)][col].resize((256,256)),(col*256,row*280+24))
            draw.text((col*256+5,row*280+5),f"{label} t={tick/FPS:.0f}s {camera}",fill="black")
    panel.save(output/"expert-vs-policy.png")
    report={"seed":args.seed,"model":str(args.model.resolve()),"task_configuration":SETTINGS,
        "teacher_success":teacher_success,"camera_visibility_initial":boxes,
        "teacher_state_prediction_errors":comparisons,
        "free_rollout_tip_error_mm_at_reference_times":{str(t/FPS):float(np.linalg.norm(tips[t]-reference_tips[t])*1000) for t in requested},
        "note":"Teacher-state errors use expert observations. Free rollout never uses expert actions. Geometric masks locate the cube only for diagnostics, never as policy input."}
    (output/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({"output":str(output),"teacher_success":teacher_success,"visibility":boxes,"comparisons":comparisons},indent=2),flush=True)


if __name__ == "__main__":
    main()
