"""Convert saved joint actions by FK and replay XYZ+force with fixed-down IK."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import mujoco
from demo import Demonstrator,HOME
from task_settings import SETTINGS
from cartesian_control import CartesianController,joint_target_to_cartesian
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes",type=int,nargs="+",default=[0,1,20,21,100,101,148,149])
    p.add_argument("--all",action="store_true",help="Check every saved episode")
    args=p.parse_args()
    root=ROOT/"outputs/datasets/lite6-approach-correction-mix-512-150"
    manifest=json.loads((root/"collection.json").read_text())
    # The adapter is independent of demo trajectories; verify matching scene geometry.
    for key in ['starts','targets','home','motion','cube_half_size','cube_mass','cameras']:
        if SETTINGS[key]!=manifest['configuration'][key]:raise ValueError(f"Scene mismatch: {key}")
    if args.all:args.episodes=[e["episode_index"] for e in manifest["episodes"]]
    table=pd.concat([pd.read_parquet(p,columns=['episode_index','frame_index','action']) for p in (root/'data').rglob('*.parquet')],ignore_index=True)
    output=ROOT/'outputs/diagnostics'/f'cartesian-replay-{time.time_ns()}';output.mkdir(parents=True)
    results=[]
    for episode in args.episodes:
        meta=manifest['episodes'][episode]
        e=Demonstrator(meta['seed']);controller=CartesianController(e)
        actions=np.stack(table[table.episode_index==episode].sort_values('frame_index')['action'])
        traces=[];lifted=False;error=''
        try:
            for i,action in enumerate(actions):
                cartesian=joint_target_to_cartesian(e,action)
                projected=controller.apply(cartesian)
                e.tick()
                cube=e.data.body('cube_red').xpos.copy()
                lifted|=bool(cube[2]>SETTINGS['success']['lifted_z'])
                traces.append({'frame':i,'cartesian_action':cartesian.tolist(),'applied_xyz':projected.tolist(),'actual_tip':e.data.site_xpos[e.site].copy().tolist(),'cube_position':cube.tolist()})
        except RuntimeError as err:error=str(err)
        pos=e.data.body('cube_red').xpos.copy();target=e.model.geom('target_red').pos
        placed=bool(np.linalg.norm(pos[:2]-target[:2])<SETTINGS['success']['xy_tolerance'] and abs(pos[2]-SETTINGS['cube_half_size'])<SETTINGS['success']['z_tolerance'])
        home_error=float(np.max(np.abs(e.data.qpos[e.qids]-HOME)))
        result={'episode':episode,'seed':meta['seed'],'type':meta['demonstration_type'],'lifted':lifted,'placed':placed,'home_error_rad':home_error,'success':bool(not error and lifted and placed and home_error<.03),'error':error,'projected_actions':controller.projected_actions,'frames_completed':len(traces),'total_frames':len(actions)}
        (output/f'episode-{episode}.json').write_text(json.dumps({'result':result,'trace':traces},indent=2))
        results.append(result);print(json.dumps(result),flush=True)
    report={'scope':'Replay of recorded expert actions converted to XYZ+force using FK, then fixed-down IK. No learned Cartesian model yet. Object positions only score outcomes.','action_names':['tip_x_m','tip_y_m','tip_z_m','gripper_force'],'results':results,'successes':sum(r['success'] for r in results)}
    (output/'report.json').write_text(json.dumps(report,indent=2))
    print('REPORT',output/'report.json',flush=True)


if __name__=='__main__':main()
