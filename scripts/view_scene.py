"""Build and view the configured Lite6 manipulation scene."""
import argparse
import random
import math
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco
import mujoco.viewer
from task_settings import SETTINGS, COLORS, CAMERAS
from workspace import sample_starts

ROOT = Path(__file__).resolve().parents[1]
SCENES = ROOT / "scenes"
SOURCE = ROOT / "assets/menagerie/ufactory_lite6/lite6_gripper_narrow.xml"
SCENE_VERSION = SETTINGS["scene_version"]


def build_scene(seed=0):
    SCENES.mkdir(exist_ok=True)
    if not SOURCE.is_file():
        raise FileNotFoundError("Robot model missing. Run: uv run python scripts/fetch_robot.py")
    robot = ET.parse(SOURCE)
    robot.getroot().find("compiler").set("meshdir", "../assets/menagerie/ufactory_lite6/assets")
    # The upstream home key contains only robot coordinates; each free cube adds 7.
    for keyframes in robot.getroot().findall("keyframe"):
        robot.getroot().remove(keyframes)
    robot.write(SCENES / "robot.xml", encoding="utf-8")
    scene = '''<mujoco model="Lite6 - single cube">
  <include file="robot.xml"/>
  <option timestep="0.002"/>
  <visual>
    <headlight diffuse="0.4 0.4 0.4" ambient="0.2 0.2 0.2" specular="0 0 0"/>
    <global azimuth="135" elevation="-25"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.6 0.7 0.8" rgb2="0.9 0.9 0.9" width="512" height="3072"/>
  </asset>
  <worldbody>
    <light pos="0.3 -0.3 1.5" dir="0 0 -1" directional="true" diffuse="0.5 0.5 0.5"/>
    <geom name="floor" type="plane" size="1 1 0.05" rgba="0.65 0.68 0.72 1"/>
  </worldbody>
</mujoco>'''
    tree = ET.fromstring(scene)
    visual = tree.find("visual")
    visual.find("global").set("offwidth", str(SETTINGS["recording"]["image_size"]))
    visual.find("global").set("offheight", str(SETTINGS["recording"]["image_size"]))
    world = tree.find("worldbody")
    def vector_text(values):
        return " ".join(str(v) for v in values)

    for camera in SETTINGS["cameras"]:
        if "xyaxes" in camera:
            axes = camera["xyaxes"]
        else:
            # MJCF cameras look along local -Z; compute axes from a world target.
            z = [a-b for a,b in zip(camera["pos"], camera["look_at"])]
            norm = math.sqrt(sum(v*v for v in z))
            if norm < 1e-8:
                raise ValueError("Camera position and target must differ")
            z = [v/norm for v in z]
            x = [-z[1], z[0], 0.]
            norm = math.sqrt(sum(v*v for v in x))
            if norm < 1e-8:
                x = [1.,0.,0.]
            else:
                x = [v/norm for v in x]
            y = [z[1]*x[2]-z[2]*x[1], z[2]*x[0]-z[0]*x[2], z[0]*x[1]-z[1]*x[0]]
            axes = x+y
        ET.SubElement(world, "camera", name=camera["name"], pos=vector_text(camera["pos"]),
                      xyaxes=vector_text(axes), fovy=str(camera["fovy"]))
    rng = random.Random(seed)
    colors = [(obj["name"], obj["rgba"]) for obj in SETTINGS["objects"]]
    half = SETTINGS["cube_half_size"]
    start_cfg, target_cfg = SETTINGS["starts"], SETTINGS["targets"]
    # All colors sample the same area; keep enough room for an open gripper.
    starts = sample_starts(rng, len(colors), start_cfg, target_cfg)
    if target_cfg.get("mode", "random") == "fixed":
        targets = target_cfg["positions"]
    else:
        targets = []
        for _ in colors:
            for attempt in range(1000):
                candidate = (rng.uniform(*target_cfg["x"]), rng.uniform(*target_cfg["y"]))
                if all((candidate[0]-x)**2+(candidate[1]-y)**2 >= target_cfg["min_distance"]**2 for x,y in targets):
                    targets.append(candidate)
                    break
            else:
                raise RuntimeError("Could not sample separated target positions")
    for i, (name, color) in enumerate(colors):
        x, y = starts[i]
        body = ET.SubElement(world, "body", name=f"cube_{name}", pos=f"{x} {y} {half}")
        ET.SubElement(body, "freejoint", name=f"cube_{name}_joint")
        ET.SubElement(body, "geom", name=f"cube_{name}", type="box", size=f"{half} {half} {half}", mass=str(SETTINGS["cube_mass"]), rgba=color, friction="1 0.01 0.001")
        # Purely visual patches: they do not affect cube contact with the floor.
        ET.SubElement(world, "geom", name=f"target_{name}", type="box", pos=f"{targets[i][0]} {targets[i][1]} 0.0005", size=f"{SETTINGS['target_half_size']} {SETTINGS['target_half_size']} 0.0005", rgba=SETTINGS["objects"][i].get("target_rgba", color), contype="0", conaffinity="0")
    path = SCENES / "single_cube.xml"
    ET.ElementTree(tree).write(path, encoding="utf-8", xml_declaration=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0, help="Initial cube layout seed")
    args = parser.parse_args()
    model = mujoco.MjModel.from_xml_path(str(build_scene(args.seed)))
    data = mujoco.MjData(model)
    home = SETTINGS["home"]
    for i, value in enumerate(home):
        data.qpos[model.joint(f"joint{i+1}").qposadr[0]] = value
        data.ctrl[i] = value
    data.qpos[model.joint("gripper_left_finger").qposadr[0]] = -0.008
    data.qpos[model.joint("gripper_right_finger").qposadr[0]] = 0.008
    data.ctrl[model.actuator("gripper").id] = -5
    mujoco.mj_forward(model, data)
    print(f"Loaded: {model.nu} actuators (6 arm + gripper), {len(COLORS)} cube(s), {len(COLORS)} target(s), {len(CAMERAS)} cameras.", flush=True)
    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
        viewer.cam.lookat[:] = [0.15, 0, 0.30]
        viewer.cam.distance = 1.45
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -25
        while viewer.is_running():
            start = time.monotonic()
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(max(0, model.opt.timestep - (time.monotonic() - start)))


if __name__ == "__main__":
    main()
