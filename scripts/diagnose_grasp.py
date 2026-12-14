"""Measure free policy grasp geometry and contacts against a scripted reference."""
import os
os.environ["HF_HUB_OFFLINE"]="1"
import argparse
import csv
import json
from pathlib import Path
import time
import numpy as np
import torch
import mujoco
from demo import Demonstrator
from task_settings import CAMERAS, IMAGE_SIZE
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
ROOT=Path(__file__).resolve().parents[1]


def measure(e):
    cube=e.data.body("cube_red").xpos.copy()
    tip=e.data.site_xpos[e.site].copy()
    contacts=[]
    cubeid=e.model.geom("cube_red").id
    for contact in e.data.contact:
        if cubeid in (contact.geom1,contact.geom2):
            other=contact.geom2 if contact.geom1==cubeid else contact.geom1
            contacts.append(mujoco.mj_id2name(e.model,mujoco.mjtObj.mjOBJ_GEOM,other))
    e.ik_data.qpos[:]=e.data.qpos
    e.ik_data.qpos[e.qids]=e.data.ctrl[:6]
    mujoco.mj_forward(e.model,e.ik_data)
    target_tip=e.ik_data.site_xpos[e.site].copy()
    left=e.data.qpos[e.model.joint("gripper_left_finger").qposadr[0]]
    right=e.data.qpos[e.model.joint("gripper_right_finger").qposadr[0]]
    return dict(time_s=float(e.data.time),tip_x=tip[0],tip_y=tip[1],tip_z=tip[2],
                commanded_tip_x=float(target_tip[0]),commanded_tip_y=float(target_tip[1]),commanded_tip_z=float(target_tip[2]),
                max_joint_tracking_error_rad=float(np.abs(e.data.ctrl[:6]-e.data.qpos[e.qids]).max()),
                cube_x=cube[0],cube_y=cube[1],cube_z=cube[2],
                xy_error_mm=float(np.linalg.norm(tip[:2]-cube[:2])*1000),
                z_error_mm=float((tip[2]-cube[2])*1000),
                opening_state=float(np.clip((right-left)/.0162,0,1)),
                motor_command=float(e.data.ctrl[e.gripper]),
                left_contact="gripper_left_finger" in contacts,
                right_contact="gripper_right_finger" in contacts,contacts=contacts)


def summarize(rows):
    closed=[r for r in rows if r["motor_command"]>0]
    low=[r for r in rows if r["tip_z"]<.03]
    return dict(first_positive_command=next((r for r in rows if r["motor_command"]>0),None),
                first_left_contact=next((r for r in rows if r["left_contact"]),None),
                first_right_contact=next((r for r in rows if r["right_contact"]),None),
                both_fingers_contact_ticks=sum(r["left_contact"] and r["right_contact"] for r in rows),
                maximum_cube_height_m=max(r["cube_z"] for r in rows),
                minimum_xy_error_at_low_tip_mm=min((r["xy_error_mm"] for r in low),default=None),
                best_low_alignment=min(low,key=lambda r:r["xy_error_mm"]) if low else None,
                positive_command_ticks=len(closed))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=200)
    p.add_argument("--model",type=Path,default=ROOT/"models/act-lite6-single-cube-wide-512-chunk25")
    p.add_argument("--seconds",type=float,default=30)
    p.add_argument("--gripper-mode",choices=["continuous","binary_sign"],default="continuous")
    p.add_argument("--action-steps",type=int,help="Override executed actions per observation")
    args=p.parse_args()
    output=ROOT/"outputs/diagnostics"/f"grasp-{args.seed}-{time.time_ns()}";output.mkdir(parents=True)
    torch.set_num_threads(4)
    cfg=ACTConfig.from_pretrained(str(args.model.resolve()),local_files_only=True)
    cfg.device="cpu";cfg.pretrained_backbone_weights=None
    if args.action_steps is not None:
        if not 1<=args.action_steps<=cfg.chunk_size:p.error("Invalid action horizon")
        cfg.n_action_steps=args.action_steps
    policy=ACTPolicy.from_pretrained(str(args.model.resolve()),config=cfg,local_files_only=True,strict=True).eval()
    pre,post=make_pre_post_processors(cfg,pretrained_path=str(args.model.resolve()),preprocessor_overrides={"device_processor":{"device":"cpu"}},postprocessor_overrides={"device_processor":{"device":"cpu"}})
    traces={"expert":[],"policy":[]}
    e=Demonstrator(args.seed);e.tick_callback=lambda x:traces["expert"].append(measure(x))
    success=e.run()
    e=Demonstrator(args.seed);renderer=mujoco.Renderer(e.model,height=IMAGE_SIZE,width=IMAGE_SIZE)
    policy.reset()
    cartesian=tuple(cfg.output_features["action"].shape)==(4,)
    controller=None
    if cartesian:
        from cartesian_control import CartesianController
        controller=CartesianController(e,gripper_mode=args.gripper_mode)
    try:
        for tick in range(round(args.seconds/e.dt)):
            if tick%cfg.n_action_steps==0:
                left=e.data.qpos[e.model.joint("gripper_left_finger").qposadr[0]]
                right=e.data.qpos[e.model.joint("gripper_right_finger").qposadr[0]]
                obs={"observation.state":torch.from_numpy(np.r_[e.data.qpos[e.qids],np.clip((right-left)/.0162,0,1)].astype(np.float32))}
                for camera in CAMERAS:
                    renderer.update_scene(e.data,camera=camera)
                    obs[f"observation.images.{camera}"]=torch.from_numpy(renderer.render().copy()).permute(2,0,1).float()/255
                batch=pre(obs)
            with torch.inference_mode():action=post(policy.select_action(batch)).squeeze(0).numpy()
            if cartesian:
                controller.apply(action)
            else:
                e.data.ctrl[:]=np.clip(action,e.model.actuator_ctrlrange[:,0],e.model.actuator_ctrlrange[:,1])
            sample=measure(e)
            sample["raw_gripper_command"]=float(action[-1])
            if cartesian:sample["raw_cartesian_z"]=float(action[2])
            traces["policy"].append(sample);e.tick()
            if tick%250==0:print(f"t={e.data.time:.1f}s cube_z={sample['cube_z']:.4f} grip={sample['motor_command']:.2f}",flush=True)
    finally:renderer.close()
    for label,rows in traces.items():
        with (output/f"{label}.csv").open("w",newline="") as handle:
            writer=csv.DictWriter(handle,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    report={"model":str(args.model.resolve()),"seed":args.seed,"expert_success":success,"action_representation":"cartesian_xyz_force_with_IK" if cartesian else "joint_targets","action_steps":cfg.n_action_steps,"gripper_mode":args.gripper_mode,
            "summaries":{label:summarize(rows) for label,rows in traces.items()},
            "note":"Commanded tip position is forward kinematics of the commanded joint targets, not a velocity command or guarantee of dynamic motion. Tip is the MJCF end_effector reference. A positive motor command is closing force, not proof of a grip. Contacts and object coordinates are diagnostics only."}
    (output/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print('REPORT',output,flush=True)
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":main()
