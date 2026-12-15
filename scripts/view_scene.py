"""Build and view Lite6 with cubes and matching target markers from task.json."""
import argparse
import math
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

# Keep in sync with the <camera> tags written in build_scene().
CAMERAS = (
    {"name": "front", "pos": (0.26, -0.42, 0.28), "xyaxes": (1.0, 0.0, 0.0, 0.0, 0.5130, 0.8584), "fovy": 33.0},
    {"name": "side", "pos": (0.68, 0.015, 0.26), "xyaxes": (0.0, 1.0, 0.0, -0.4961, 0.0, 0.8682), "fovy": 39.0},
)
# Require objects inside this fraction of the half-FOV so cubes aren't clipped at edges.
FOV_MARGIN = 0.90


def _camera_axes(xyaxes):
    x = (xyaxes[0], xyaxes[1], xyaxes[2])
    y = (xyaxes[3], xyaxes[4], xyaxes[5])
    z = (
        x[1] * y[2] - x[2] * y[1],
        x[2] * y[0] - x[0] * y[2],
        x[0] * y[1] - x[1] * y[0],
    )
    return x, y, z


def point_in_all_cameras(xyz, margin=FOV_MARGIN):
    """True if world point projects inside every fixed camera FOV (with margin)."""
    px, py, pz = xyz
    for cam in CAMERAS:
        cx, cy, cz = cam["pos"]
        x_axis, y_axis, z_axis = _camera_axes(cam["xyaxes"])
        vx, vy, vz = px - cx, py - cy, pz - cz
        # Camera looks along -z; reject points behind the lens.
        z_cam = vx * z_axis[0] + vy * z_axis[1] + vz * z_axis[2]
        if z_cam >= -1e-6:
            return False
        x_cam = vx * x_axis[0] + vy * x_axis[1] + vz * x_axis[2]
        y_cam = vx * y_axis[0] + vy * y_axis[1] + vz * y_axis[2]
        lim = math.tan(math.radians(cam["fovy"]) / 2.0) * margin
        if abs(x_cam / -z_cam) > lim or abs(y_cam / -z_cam) > lim:
            return False
    return True


def _sample_points(rng, count, x_range, y_range, min_distance, z):
    points = []
    for _ in range(count):
        for _attempt in range(2000):
            candidate = (rng.uniform(*x_range), rng.uniform(*y_range))
            if any((candidate[0] - x) ** 2 + (candidate[1] - y) ** 2 < min_distance ** 2 for x, y in points):
                continue
            if not point_in_all_cameras((candidate[0], candidate[1], z)):
                continue
            points.append(candidate)
            break
        else:
            raise RuntimeError(
                "Could not sample separated in-FOV positions; shrink ranges or relax FOV_MARGIN"
            )
    return points


def build_scene(seed=0):
    SCENES.mkdir(exist_ok=True)
    if not SOURCE.is_file():
        raise FileNotFoundError("Robot model missing. Run: uv run python scripts/fetch_robot.py")
    robot = ET.parse(SOURCE)
    robot.getroot().find("compiler").set("meshdir", "../assets/menagerie/ufactory_lite6/assets")
    # The upstream home key contains only robot coordinates; each free cube adds 7.
    for keyframes in robot.getroot().findall("keyframe"):
        robot.getroot().remove(keyframes)
    # Stronger finger friction reduces slip during scripted and learned grasps.
    finger_friction = SETTINGS.get("finger_friction", "1.5 0.05 0.001")
    for geom_name in ("gripper_left_finger", "gripper_right_finger"):
        geom = robot.getroot().find(f".//geom[@name='{geom_name}']")
        if geom is not None:
            geom.set("friction", finger_friction)
    robot.write(SCENES / "robot.xml", encoding="utf-8")
    colors = [(obj["name"], obj["rgba"]) for obj in SETTINGS["objects"]]
    n_objects = len(colors)
    # Cameras frame the start+target workspace tightly. The 12 mm cube cannot be
    # enlarged (narrow gripper), so distance and FOV are the only levers for pixel
    # size. The old elevated "top" view is replaced by a side view from +x: the arm
    # no longer sits between the lens and the cube during grasp/place.
    front, side = CAMERAS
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
    <camera name="{front['name']}" pos="{front['pos'][0]} {front['pos'][1]} {front['pos'][2]}" xyaxes="{' '.join(str(v) for v in front['xyaxes'])}" fovy="{front['fovy']}"/>
    <camera name="{side['name']}" pos="{side['pos'][0]} {side['pos'][1]} {side['pos'][2]}" xyaxes="{' '.join(str(v) for v in side['xyaxes'])}" fovy="{side['fovy']}"/>
  </worldbody>
</mujoco>'''
    tree = ET.fromstring(scene)
    world = tree.find("worldbody")
    rng = random.Random(seed)
    half = SETTINGS["cube_half_size"]
    start_cfg, target_cfg = SETTINGS["starts"], SETTINGS["targets"]
    # Sample only layouts visible to both cameras (FOV_MARGIN), with separation.
    starts = _sample_points(rng, len(colors), start_cfg["x"], start_cfg["y"], start_cfg["min_distance"], half)
    targets = _sample_points(
        rng, len(colors), target_cfg["x"], target_cfg["y"], target_cfg["min_distance"], 0.0005
    )
    for i, (name, color) in enumerate(colors):
        x, y = starts[i]
        body = ET.SubElement(world, "body", name=f"cube_{name}", pos=f"{x} {y} {half}")
        ET.SubElement(body, "freejoint", name=f"cube_{name}_joint")
        ET.SubElement(
            body,
            "geom",
            name=f"cube_{name}",
            type="box",
            size=f"{half} {half} {half}",
            mass=str(SETTINGS["cube_mass"]),
            rgba=color,
            friction=str(SETTINGS.get("cube_friction", "1.5 0.05 0.001")),
        )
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
