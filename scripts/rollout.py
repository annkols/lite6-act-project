"""Run the LOCAL trained ACT policy in MuJoCo, without the scripted expert."""
import os
# Model, processors and simulator assets are loaded only from local files.
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import torch
import mujoco
import mujoco.viewer
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from view_scene import build_scene, SCENE_VERSION
from task_settings import SETTINGS, COLORS

ROOT = Path(__file__).resolve().parents[1]
HOME = np.asarray(SETTINGS["home"], dtype=float)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=ROOT/'models/act-lite6-random-targets')
    p.add_argument('--seed', type=int, default=1000, help='Use a new layout, outside the initial training seed range')
    p.add_argument('--seconds', type=float, default=60.)
    p.add_argument('--headless', action='store_true')
    p.add_argument('--action-steps', type=int, default=50, help='Execute this many predicted actions before observing again (1..100)')
    p.add_argument('--binary-gripper', action='store_true', default=True,
                   help='Snap gripper command to fully closed/open (reduces slip from weak close forces)')
    p.add_argument('--no-binary-gripper', action='store_false', dest='binary_gripper')
    args = p.parse_args()
    if args.seconds <= 0 or not 1 <= args.action_steps <= 100:
        p.error('seconds must be positive and action-steps must be in 1..100')
    path = args.model.resolve()
    if not (path/'model.safetensors').is_file():
        p.error(f'Model weights not found: {path}')
    torch.set_num_threads(4)
    config = ACTConfig.from_pretrained(str(path), local_files_only=True)
    config.device = 'cpu'
    # All backbone weights are already in model.safetensors; do not download ImageNet weights.
    config.pretrained_backbone_weights = None
    config.n_action_steps = args.action_steps
    policy = ACTPolicy.from_pretrained(str(path), config=config, local_files_only=True, strict=True)
    policy.eval()
    policy.reset()
    pre, post = make_pre_post_processors(
        policy.config, pretrained_path=str(path),
        preprocessor_overrides={'device_processor': {'device': 'cpu'}},
        postprocessor_overrides={'device_processor': {'device': 'cpu'}},
    )
    model = mujoco.MjModel.from_xml_path(str(build_scene(args.seed)))
    data = mujoco.MjData(model)
    qids = np.array([model.joint(f'joint{i}').qposadr[0] for i in range(1,7)])
    left = model.joint('gripper_left_finger').qposadr[0]
    right = model.joint('gripper_right_finger').qposadr[0]
    data.qpos[qids] = HOME
    data.qpos[left] = -0.008
    data.qpos[right] = 0.008
    data.ctrl[:6] = HOME
    data.ctrl[model.actuator('gripper').id] = -5
    mujoco.mj_forward(model,data)
    steps_per_tick = 10
    dt = steps_per_tick*model.opt.timestep
    total_ticks = round(args.seconds/dt)
    cameras = {'front': 'observation.images.front', 'side': 'observation.images.side'}
    width = policy.config.input_features['observation.images.front'].shape[2]
    height = policy.config.input_features['observation.images.front'].shape[1]
    renderer = mujoco.Renderer(model,height=height,width=width)
    limits = model.actuator_ctrlrange.copy()
    lifted = {c: False for c in COLORS}
    ever_placed = {c: False for c in COLORS}
    stable_ticks = 0
    success = False
    context = nullcontext(None) if args.headless else mujoco.viewer.launch_passive(model,data,show_left_ui=False,show_right_ui=False)
    print(f'LOCAL ACT on CPU; seed={args.seed}; action_steps={args.action_steps}; no scripted IK or object coordinates in policy input.',flush=True)
    start_wall = time.monotonic()
    completed_ticks = 0
    try:
        with context as viewer, torch.inference_mode():
            if viewer is not None:
                viewer.cam.lookat[:] = [0.15,0,0.30]
                viewer.cam.distance = 1.45
                viewer.cam.azimuth = 135
                viewer.cam.elevation = -25
            batch = None
            placed = {c: False for c in COLORS}
            home_error = float(np.max(np.abs(data.qpos[qids]-HOME)))
            for tick in range(total_ticks):
                start_tick = time.monotonic()
                if viewer is not None and not viewer.is_running():
                    break
                # ACT executes a chunk between observations; render only when replanning.
                if tick % args.action_steps == 0:
                    opening = np.clip((data.qpos[right]-data.qpos[left])/0.0162,0,1)
                    obs = {'observation.state': torch.from_numpy(np.r_[data.qpos[qids],opening].astype(np.float32))}
                    for camera,key in cameras.items():
                        renderer.update_scene(data,camera=camera)
                        image = renderer.render().copy()
                        obs[key] = torch.from_numpy(image).permute(2,0,1).float()/255.
                    batch = pre(obs)
                action = post(policy.select_action(batch)).squeeze(0).cpu().numpy()
                if action.shape != (7,) or not np.isfinite(action).all():
                    raise RuntimeError(f'Invalid model action: {action}')
                if args.binary_gripper:
                    # Expert demos use ± extremes; weak intermediate close forces cause slip.
                    action[6] = 10.0 if action[6] >= 0.0 else -5.0
                data.ctrl[:] = np.clip(action,limits[:,0],limits[:,1])
                for _ in range(steps_per_tick):
                    mujoco.mj_step(model,data)
                if not np.isfinite(data.qpos).all():
                    raise RuntimeError('Non-finite simulation state')
                placed = {}
                # Object coordinates are read ONLY for scoring, never for selecting actions.
                for c in COLORS:
                    pos = data.body(f'cube_{c}').xpos
                    target = model.geom(f'target_{c}').pos
                    lifted[c] |= bool(pos[2]>SETTINGS["success"]["lifted_z"])
                    placed[c] = bool(np.linalg.norm(pos[:2]-target[:2])<SETTINGS["success"]["xy_tolerance"] and abs(pos[2]-SETTINGS["cube_half_size"])<SETTINGS["success"]["z_tolerance"])
                    ever_placed[c] |= placed[c]
                home_error = float(np.max(np.abs(data.qpos[qids]-HOME)))
                stable_ticks = stable_ticks+1 if all(placed.values()) and all(lifted.values()) and home_error<.03 else 0
                completed_ticks = tick+1
                if tick % 250 == 0:
                    print(f't={data.time:.1f}s placed={sum(placed.values())}/{len(COLORS)}; lifted={sum(lifted.values())}/{len(COLORS)}; home_error={home_error:.3f}',flush=True)
                if viewer is not None:
                    viewer.sync()
                    time.sleep(max(0,dt-(time.monotonic()-start_tick)))
                if stable_ticks>=round(1./dt):
                    success = True
                    break
            result = {
                'policy':str(path),'scene_version':SCENE_VERSION,'seed':args.seed,
                'action_steps':args.action_steps,'simulation_seconds':float(data.time),
                'wall_seconds':time.monotonic()-start_wall,'completed_ticks':completed_ticks,
                'lifted':lifted,'ever_placed':ever_placed,'finally_placed':placed,
                'home_error_rad':home_error,'success':success,
                'final_positions':{c:data.body(f'cube_{c}').xpos.tolist() for c in COLORS},
                'targets':{c:model.geom(f'target_{c}').pos.tolist() for c in COLORS},
            }
            dest=ROOT/'outputs/eval'
            dest.mkdir(parents=True,exist_ok=True)
            result_path=dest/f'act-seed-{args.seed}-actions-{args.action_steps}-{time.time_ns()}.json'
            result_path.write_text(json.dumps(result,indent=2),encoding='utf-8')
            print(json.dumps(result,indent=2),flush=True)
            print(f'Results: {result_path}',flush=True)
            if viewer is not None and viewer.is_running():
                print('Finished. Close the window to exit.',flush=True)
                # Freeze the final result rather than running the demonstrator after inference.
                while viewer.is_running():
                    viewer.sync()
                    time.sleep(.03)
    finally:
        renderer.close()


if __name__ == '__main__':
    main()
