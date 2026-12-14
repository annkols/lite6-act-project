"""Check selected video frames against replay and verify checkpoint normalization."""
import os
os.environ["HF_HUB_OFFLINE"]="1"
import json,time
from pathlib import Path
import numpy as np
import pandas as pd
import av
import torch
import mujoco
from safetensors.torch import load_file
from demo import Demonstrator
from task_settings import CAMERAS,IMAGE_SIZE
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.factory import make_pre_post_processors
ROOT=Path(__file__).resolve().parents[1]


def main():
    root=ROOT/"outputs/datasets/lite6-approach-correction-mix-512-150"
    model=ROOT/"models/act-lite6-approach-correction-mix-512-chunk25"
    output=ROOT/"outputs/diagnostics"/f"input-pipeline-{time.time_ns()}";output.mkdir(parents=True)
    manifest=json.loads((root/"collection.json").read_text())
    data=pd.concat([pd.read_parquet(p,columns=["episode_index","frame_index","action","observation.state"]) for p in (root/"data").rglob("*.parquet")],ignore_index=True)
    meta=pd.concat([pd.read_parquet(p,columns=["episode_index",*[f"videos/observation.images.{c}/{k}" for c in CAMERAS for k in ("chunk_index","file_index","from_timestamp")]]) for p in (root/"meta/episodes").rglob("*.parquet")],ignore_index=True)
    config=ACTConfig.from_pretrained(str(model),local_files_only=True);config.device="cpu"
    pre,post=make_pre_post_processors(config,pretrained_path=str(model),preprocessor_overrides={"device_processor":{"device":"cpu"}},postprocessor_overrides={"device_processor":{"device":"cpu"}})
    saved=load_file(str(model/"policy_preprocessor_step_3_normalizer_processor.safetensors"))
    unnorm=load_file(str(model/"policy_postprocessor_step_0_unnormalizer_processor.safetensors"))
    assert torch.equal(saved['action.mean'],unnorm['action.mean']) and torch.equal(saved['action.std'],unnorm['action.std'])
    results=[];normalization=[]
    for episode in [0,1]:
        entry=manifest['episodes'][episode];frames=data[data.episode_index==episode].sort_values('frame_index');episode_meta=meta[meta.episode_index==episode].iloc[0]
        indices=[0,100,200,250,300,400,600,900]
        video={}
        for c in CAMERAS:
            prefix=f"videos/observation.images.{c}"
            path=root/prefix/f"chunk-{int(episode_meta[prefix+'/chunk_index']):03d}"/f"file-{int(episode_meta[prefix+'/file_index']):03d}.mp4"
            start=round(float(episode_meta[prefix+'/from_timestamp'])*50)
            with av.open(str(path)) as container:
                for i,frame in enumerate(container.decode(video=0)):
                    j=i-start
                    if j in indices:video[(c,j)]=frame.to_ndarray(format='rgb24')
                    if j>max(indices):break
        robot=Demonstrator(entry['seed']);renderer=mujoco.Renderer(robot.model,height=IMAGE_SIZE,width=IMAGE_SIZE)
        for tick,(state,action) in enumerate(zip(frames['observation.state'],frames['action'])):
            if tick in indices:
                obs={'observation.state':torch.from_numpy(np.asarray(state).copy()),'action':torch.from_numpy(np.asarray(action).copy())}
                for c in CAMERAS:
                    renderer.update_scene(robot.data,camera=c);render=renderer.render().copy();recorded=video[(c,tick)]
                    diff=np.abs(render.astype(float)-recorded.astype(float))
                    results.append(dict(episode=episode,frame=tick,camera=c,mean_rgb_error_255=float(diff.mean()),percent_pixels_max_channel_error_over_30=float((diff.max(axis=2)>30).mean()*100)))
                    obs[f'observation.images.{c}']=torch.from_numpy(recorded.copy()).permute(2,0,1).float()/255
                batch=pre(obs)
                state_expected=(obs['observation.state']-saved['observation.state.mean'])/(saved['observation.state.std']+1e-8)
                action_expected=(obs['action']-saved['action.mean'])/(saved['action.std']+1e-8)
                image_errors=[]
                for c in CAMERAS:
                    key=f'observation.images.{c}'
                    expected=(obs[key]-saved[key+'.mean'])/(saved[key+'.std']+1e-8)
                    image_errors.append(float((batch[key][0]-expected).abs().max()))
                back=post(batch['action']).squeeze(0)
                normalization.append(dict(episode=episode,frame=tick,state_formula_error=float((batch['observation.state'][0]-state_expected).abs().max()),action_formula_error=float((batch['action'][0]-action_expected).abs().max()),image_formula_max_error=max(image_errors),action_roundtrip_error=float((back-obs['action']).abs().max())))
            robot.data.ctrl[:]=np.clip(action,robot.model.actuator_ctrlrange[:,0],robot.model.actuator_ctrlrange[:,1])
            for _ in range(robot.steps_per_tick):mujoco.mj_step(robot.model,robot.data)
            if tick>=max(indices):break
        renderer.close()
    report={'scope':'Two episodes (standard/correction), 8 selected frames each, all 3 cameras. Lossy H264 differences expected. Normalization formula uses saved checkpoint stats; this does not prove all training internals correct.',
            'video_comparisons':results,'normalization':normalization,'matching_action_pre_post_stats':True,
            'camera_saved_means':{c:saved[f'observation.images.{c}.mean'].flatten().tolist() for c in CAMERAS}}
    (output/'report.json').write_text(json.dumps(report,indent=2))
    print('REPORT',output/'report.json')
    print('RGB errors min/max',min(r['mean_rgb_error_255'] for r in results),max(r['mean_rgb_error_255'] for r in results))
    print('Normalization maxima',{k:max(r[k] for r in normalization) for k in ['state_formula_error','action_formula_error','image_formula_max_error','action_roundtrip_error']})
    print('Saved image means',report['camera_saved_means'])


if __name__=='__main__':main()
