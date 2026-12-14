"""Render workspace camera checks, including visible cube pixels and frame margins."""
import json
from pathlib import Path
import random
import time
import numpy as np
import mujoco
from PIL import Image, ImageDraw
from demo import Demonstrator
from task_settings import SETTINGS, CAMERAS, IMAGE_SIZE
from workspace import valid_start, sample_starts

ROOT=Path(__file__).resolve().parents[1]


def main():
    output=ROOT/"outputs/checks"/f"cameras-{IMAGE_SIZE}-{time.time_ns()}"
    output.mkdir(parents=True)
    expert=Demonstrator(200)
    renderer=mujoco.Renderer(expert.model,height=IMAGE_SIZE,width=IMAGE_SIZE)
    joint=expert.model.joint("cube_red_joint").qposadr[0]
    starts=SETTINGS["starts"]
    targets=SETTINGS["targets"]["positions"]
    points=[(float(x),float(y)) for x in np.linspace(*starts["x"],9) for y in np.linspace(*starts["y"],17)
            if valid_start((x,y),starts,targets)]
    stats=[]
    selected={}
    anchors=[(.16,-.24),(.25,-.24),(.34,-.24),(.16,0),(.34,0),(.16,.24),(.25,.24),(.34,.24)]
    for i,anchor in enumerate(anchors):
        selected[min(points,key=lambda p:np.linalg.norm(np.asarray(p)-anchor))]=f"edge-{i}"
    selected[sample_starts(random.Random(200),1,starts,SETTINGS["targets"])[0]]="seed-200"
    examples=[]
    try:
        for index,xy in enumerate(points+list(selected)):
            expert.data.qpos[joint:joint+3]=[*xy,SETTINGS["cube_half_size"]]
            mujoco.mj_forward(expert.model,expert.data)
            frames=[]
            record={"xy":xy,"cameras":{}}
            for camera in CAMERAS:
                renderer.update_scene(expert.data,camera=camera)
                renderer.enable_segmentation_rendering()
                segmentation=renderer.render().copy()
                renderer.disable_segmentation_rendering()
                mask=(segmentation[:,:,0]==expert.model.geom("cube_red").id)&(segmentation[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM))
                y,x=np.where(mask)
                entry={"visible_pixels":int(len(x)),"bbox":None}
                if len(x):
                    entry["bbox"]=[int(x.min()),int(y.min()),int(x.max()),int(y.max())]
                    entry["width"]=int(x.max()-x.min()+1)
                    entry["height"]=int(y.max()-y.min()+1)
                record["cameras"][camera]=entry
                if index>=len(points):
                    frame=Image.fromarray(renderer.render().copy())
                    frames.append(frame)
                    frame.save(output/f"{selected[xy]}-{camera}.png")
            stats.append(record)
            if frames:examples.append((selected[xy],xy,frames,record))
    finally:
        renderer.close()
    montage=Image.new("RGB",(len(CAMERAS)*256,len(examples)*280),"white")
    draw=ImageDraw.Draw(montage)
    for row,(label,xy,frames,record) in enumerate(examples):
        for col,(camera,frame) in enumerate(zip(CAMERAS,frames)):
            montage.paste(frame.resize((256,256)),(col*256,row*280+24))
            e=record["cameras"][camera]
            draw.text((col*256+3,row*280+4),f"{label} {camera} cube={e.get('width',0)}x{e.get('height',0)}px",fill="black")
    montage.save(output/"workspace-preview.png")
    seed200=next(e for e in examples if e[0]=="seed-200")
    closeups=Image.new("RGB",(3*256,2*280),"white");draw=ImageDraw.Draw(closeups)
    for col,(camera,frame) in enumerate(zip(CAMERAS,seed200[2])):
        frame.save(output/f"seed-200-{camera}.png")
        closeups.paste(frame.resize((256,256)),(col*256,24))
        draw.text((col*256+4,4),f"{camera}: full {IMAGE_SIZE} image scaled to fit",fill="black")
        e=seed200[3]["cameras"][camera]
        if e["bbox"]:
            x0,y0,x1,y1=e["bbox"];cx,cy=(x0+x1)//2,(y0+y1)//2
            closeups.paste(frame.crop((cx-16,cy-16,cx+16,cy+16)).resize((256,256),Image.Resampling.NEAREST),(col*256,304))
            draw.text((col*256+4,284),f"8x crop; cube {e['width']}x{e['height']}px",fill="black")
    closeups.save(output/"seed-200-detail.png")
    summary={"image_size":IMAGE_SIZE,"configuration":SETTINGS,"tested_points":len(points),
        "per_camera":{camera:{"minimum_visible_pixels":min(r["cameras"][camera]["visible_pixels"] for r in stats),
                              "fully_hidden_points":sum(r["cameras"][camera]["visible_pixels"]==0 for r in stats)} for camera in CAMERAS},
        "points_hidden_in_all_cameras":sum(all(e["visible_pixels"]==0 for e in r["cameras"].values()) for r in stats),
        "seed200":seed200[3],"points":stats,
        "scope":"Initial HOME pose only; a grid checks coverage, not visibility throughout every motion. Segmentation is diagnostic only."}
    (output/"report.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps({"output":str(output),"per_camera":summary["per_camera"],"seed200":summary["seed200"],"tested_points":len(points)},indent=2))


if __name__=="__main__":
    main()
