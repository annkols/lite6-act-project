"""Replay saved dataset controls through rollout physics, without policy or expert actions."""
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np
import pandas as pd
import mujoco
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,default=ROOT/"outputs/datasets/lite6-approach-correction-mix-512-150")
    p.add_argument("--episodes",type=int,nargs="+",default=[0,1,20,21,100,101,148,149])
    args=p.parse_args()
    root=args.dataset.resolve();manifest=json.loads((root/"collection.json").read_text())
    output=ROOT/"outputs/diagnostics"/f"action-replay-{time.time_ns()}";output.mkdir(parents=True)
    config_path=output/"recording-task.json";config_path.write_text(json.dumps(manifest["configuration"]))
    os.environ["LITE6_TASK_CONFIG"]=str(config_path)
    from demo import Demonstrator,HOME
    from task_settings import SETTINGS,FPS
    table=pd.concat([pd.read_parquet(path,columns=["episode_index","frame_index","observation.state","action"]) for path in sorted((root/"data").rglob("*.parquet"))],ignore_index=True)
    results=[]
    for index in args.episodes:
        entry=next(x for x in manifest["episodes"] if x["episode_index"]==index)
        frames=table[table.episode_index==index].sort_values("frame_index")
        if len(frames)!=entry["frames"]:raise ValueError("Frame count mismatch")
        robot=Demonstrator(entry["seed"])
        initial=robot.data.body("cube_red").xpos.copy()
        assert np.allclose(initial,entry["layout"]["starts"]["red"])
        left=robot.model.joint("gripper_left_finger").qposadr[0]
        right=robot.model.joint("gripper_right_finger").qposadr[0]
        # Same substeps and clipping as rollout.py. No calls to expert.run(), IK or motion methods.
        substeps=round(1./FPS/robot.model.opt.timestep)
        robot.model.opt.timestep=1./FPS/substeps
        errors=[];lifted=False
        for state,action in zip(frames["observation.state"],frames["action"]):
            opening=np.clip((robot.data.qpos[right]-robot.data.qpos[left])/.0162,0,1)
            observed=np.r_[robot.data.qpos[robot.qids],opening]
            errors.append(np.abs(observed-np.asarray(state)))
            robot.data.ctrl[:]=np.clip(action,robot.model.actuator_ctrlrange[:,0],robot.model.actuator_ctrlrange[:,1])
            for _ in range(substeps):mujoco.mj_step(robot.model,robot.data)
            lifted |= bool(robot.data.body("cube_red").xpos[2]>SETTINGS["success"]["lifted_z"])
        position=robot.data.body("cube_red").xpos.copy();target=robot.model.geom("target_red").pos
        placed=bool(np.linalg.norm(position[:2]-target[:2])<SETTINGS["success"]["xy_tolerance"] and abs(position[2]-SETTINGS["cube_half_size"])<SETTINGS["success"]["z_tolerance"])
        home_error=float(np.max(np.abs(robot.data.qpos[robot.qids]-HOME)))
        errors=np.asarray(errors)
        result=dict(episode_index=index,seed=entry["seed"],demonstration_type=entry.get("demonstration_type"),frames=len(frames),lifted=lifted,placed=placed,home_error_rad=home_error,success=bool(lifted and placed and home_error<.03),
                    max_joint_state_error_rad=float(errors[:,:6].max()),mean_joint_state_error_rad=float(errors[:,:6].mean()),max_opening_state_error=float(errors[:,6].max()),final_cube_position=position.tolist())
        results.append(result);print(json.dumps(result),flush=True)
    report={"dataset":str(root),"scope":"Saved raw actions replayed with matching initial scene, at the same FPS/substeps/clipping as rollout. Tests action/state timing and physics execution, not video alignment or network normalization.","results":results,"successes":sum(x["success"] for x in results)}
    (output/"report.json").write_text(json.dumps(report,indent=2))
    print('REPORT',output/'report.json')


if __name__=="__main__":main()
