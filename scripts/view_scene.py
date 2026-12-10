"""Build and view Lite6 with cubes and matching target markers from task.json."""
import argparse
import random
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco
import mujoco.viewer
from task_settings import SETTINGS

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
    colors = [(obj["name"], obj["rgba"]) for obj in SETTINGS["objects"]]
    n_objects = len(colors)
    # Cameras frame the start+target workspace tightly. The 12 mm cube cannot be
    # enlarged (narrow gripper), so distance and FOV are the only levers for pixel
    # size. The old elevated "top" view is replaced by a side view from +x: the arm
    # no longer sits between the lens and the cube during grasp/place.
    scene = f'''<mujoco model="Lite6 - {n_objects} cube(s)">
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
    <camera name="front" pos="0.26 -0.42 0.28" xyaxes="1 0 0 0 0.5130 0.8584" fovy="30"/>
    <camera name="side" pos="0.68 0.015 0.26" xyaxes="0 1 0 -0.4961 0 0.8682" fovy="36"/>
  </worldbody>
</mujoco>'''
    tree = ET.fromstring(scene)
    world = tree.find("worldbody")
    rng = random.Random(seed)
    half = SETTINGS["cube_half_size"]
    start_cfg, target_cfg = SETTINGS["starts"], SETTINGS["targets"]
    # All colors sample the same area; keep enough room for an open gripper.
    starts = []
    for _ in colors:
        for attempt in range(1000):
            candidate = (rng.uniform(*start_cfg["x"]), rng.uniform(*start_cfg["y"]))
            if all((candidate[0]-x)**2 + (candidate[1]-y)**2 >= start_cfg["min_distance"]**2 for x,y in starts):
                starts.append(candidate)
                break
        else:
            raise RuntimeError("Could not sample separated cube positions")
    # Each destination samples independently: no fixed row or color order.
    # Separate 4-cm markers and leave room for the open gripper.
    targets = []
    for _ in colors:
        for attempt in range(1000):
            candidate = (rng.uniform(*target_cfg["x"]), rng.uniform(*target_cfg["y"]))
            if all((candidate[0]-x)**2 + (candidate[1]-y)**2 >= target_cfg["min_distance"]**2 for x,y in targets):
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
        ET.SubElement(world, "geom", name=f"target_{name}", type="box", pos=f"{targets[i][0]} {targets[i][1]} 0.0005", size=f"{SETTINGS['target_half_size']} {SETTINGS['target_half_size']} 0.0005", rgba=color, contype="0", conaffinity="0")
    path = SCENES / "scene.xml"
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
    n = len(SETTINGS["objects"])
    print(f"Loaded: {model.nu} actuators (6 arm + gripper), {n} cube(s) and {n} target marker(s).", flush=True)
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
