"""Create a separate LeRobot dataset with FK-derived XYZ + gripper force actions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from demo import Demonstrator
from cartesian_control import joint_target_to_cartesian
from lerobot.datasets.compute_stats import compute_episode_stats,aggregate_stats
ROOT=Path(__file__).resolve().parents[1]
ACTION={"dtype":"float32","shape":[4],"names":["tip_x_m","tip_y_m","tip_z_m","gripper_force"]}


def patch_metadata(table):
    metadata=dict(table.schema.metadata or {})
    if b"huggingface" in metadata:
        h=json.loads(metadata[b"huggingface"])
        if "action" in h.get("info",{}).get("features",{}):h["info"]["features"]["action"]["length"]=4
        h.pop("fingerprint",None)
        metadata[b"huggingface"]=json.dumps(h).encode()
    return table.replace_schema_metadata(metadata)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=ROOT/"outputs/datasets/lite6-approach-correction-mix-512-150")
    p.add_argument("--dest",type=Path,default=ROOT/"outputs/datasets/lite6-cartesian-mix-512-150")
    args=p.parse_args();source=args.source.resolve();dest=args.dest.resolve()
    if dest.exists():p.error(f"Destination already exists: {dest}")
    if source==dest or source in dest.parents:p.error("Use a separate sibling destination")
    manifest=json.loads((source/"collection.json").read_text())
    dest.mkdir(parents=True)
    # Metadata is copied, never linked. Immutable videos may share physical bytes locally.
    links=0;copies=0
    for path in source.rglob("*"):
        rel=path.relative_to(source)
        if not path.is_file() or rel.parts[0] in {".cache",".git","data"} or rel.name in {"collection.json","training_plan.json"}:continue
        target=dest/rel;target.parent.mkdir(parents=True,exist_ok=True)
        if rel.parts[0]=="videos":
            try:os.link(path,target);links+=1
            except OSError:shutil.copy2(path,target);copies+=1
        else:shutil.copy2(path,target)
    info=json.loads((dest/"meta/info.json").read_text());info["features"]["action"]=ACTION
    per_episode={};hashes={};robot=Demonstrator(0)
    for path in sorted((source/"data").rglob("*.parquet")):
        before=hashlib.sha256(path.read_bytes()).hexdigest()
        table=pq.read_table(path);original=np.stack(table['action'].to_pylist())
        converted=np.asarray([joint_target_to_cartesian(robot,a) for a in original],dtype=np.float32)
        assert converted.shape==(len(table),4) and np.isfinite(converted).all()
        epids=np.asarray(table['episode_index'])
        for episode in np.unique(epids):
            per_episode.setdefault(int(episode),[]).append(converted[epids==episode])
        table=table.set_column(table.schema.get_field_index('action'),'action',pa.array(converted.tolist(),type=pa.list_(pa.float32(),4)))
        table=patch_metadata(table)
        target=dest/path.relative_to(source);target.parent.mkdir(parents=True,exist_ok=True);pq.write_table(table,target)
        assert before==hashlib.sha256(path.read_bytes()).hexdigest()
        hashes[str(path.relative_to(source))]=before
        print(f"Converted {path.name}: {len(table)} frames",flush=True)
    stats={episode:compute_episode_stats({'action':np.concatenate(parts)},{'action':ACTION}) for episode,parts in per_episode.items()}
    for path in (source/'meta/episodes').rglob('*.parquet'):
        table=pq.read_table(path);episodes=table['episode_index'].to_pylist()
        for column in [name for name in table.column_names if name.startswith('stats/action/')]:
            key=column.split('/')[-1]
            values=[stats[int(i)]['action'][key].tolist() for i in episodes]
            field=table.schema.field(column)
            typ=pa.list_(field.type.value_type,4) if pa.types.is_fixed_size_list(field.type) and key!='count' else field.type
            table=table.set_column(table.schema.get_field_index(column),column,pa.array(values,type=typ))
        pq.write_table(patch_metadata(table),dest/path.relative_to(source))
    global_stats=json.loads((dest/'meta/stats.json').read_text())
    global_stats['action']={k:v.tolist() for k,v in aggregate_stats(list(stats.values()))['action'].items()}
    (dest/'meta/stats.json').write_text(json.dumps(global_stats,indent=2))
    (dest/'meta/info.json').write_text(json.dumps(info,indent=2))
    config=manifest['configuration'];config['scene_version']='cartesian-actions-mixed-512-v1'
    config['recording']['dataset_repo']='annkols/lite6-cartesian-mix-512-150'
    config['model_repo']='annkols/act-lite6-cartesian-mix-512-chunk25'
    config['action_representation']={'type':'cartesian_xyz_force','names':ACTION['names'],'orientation':'fixed downward','units':['m','m','m','motor_force'],'conversion':'FK of original commanded joint targets; no clipping in labels'}
    manifest['configuration']=config;manifest['scene_version']=config['scene_version']
    manifest['task_signature']=hashlib.sha256(json.dumps(config,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    manifest['conversion']={'source':str(source),'source_data_sha256':hashes,'video_hardlinks':links,'video_copies':copies,'created_unix':time.time(),'note':'Not newly recorded. Observation states/images stay from source demonstrations; XYZ labels are FK of joint controls. Controller replay was validated separately.'}
    (dest/'collection.json').write_text(json.dumps(manifest,indent=2))
    (dest/'README.md').write_text('---\nlicense: apache-2.0\ntags:\n- lerobot\n- mujoco\n- lite6\n---\n# Lite6 Cartesian demonstrations\n\n150 mixed demonstrations with unchanged videos and joint observations. Actions: world-frame end-effector XYZ in metres and gripper force, converted from joint targets by FK. Execution uses fixed-down IK. This dataset is not a trained policy.\n',encoding='utf-8')
    (ROOT/'configs/task-cartesian.json').write_text(json.dumps(config,indent=2)+chr(10))
    from training_plan import dataset_plan
    plan=dataset_plan(dest,batch_size=8,min_epochs=10,eval_split=.2)
    (dest/'training_plan.json').write_text(json.dumps(plan,indent=2))
    print('Dataset ready locally:',dest,flush=True)


if __name__=='__main__':main()
