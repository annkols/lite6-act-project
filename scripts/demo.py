"""Scripted single-cube demonstrator; no learned policy is used here."""
import argparse
import time
from contextlib import nullcontext
import numpy as np
import mujoco
import mujoco.viewer
from view_scene import build_scene
from task_settings import SETTINGS, COLORS, FPS

HOME = np.asarray(SETTINGS["home"], dtype=float)
DOWN = np.diag([1., -1., -1.])


class Demonstrator:
    def __init__(self, seed=0, viewer=None, approach_offset=None):
        self.model = mujoco.MjModel.from_xml_path(str(build_scene(seed)))
        self.data = mujoco.MjData(self.model)
        self.ik_data = mujoco.MjData(self.model)
        self.qids = np.array([self.model.joint(f"joint{i}").qposadr[0] for i in range(1, 7)])
        self.dofs = np.array([self.model.joint(f"joint{i}").dofadr[0] for i in range(1, 7)])
        self.limits = np.array([self.model.joint(f"joint{i}").range for i in range(1, 7)])
        self.site = self.model.site("end_effector").id
        self.gripper = self.model.actuator("gripper").id
        self.data.qpos[self.qids] = HOME
        self.data.ctrl[:6] = HOME
        self.data.qpos[self.model.joint("gripper_left_finger").qposadr[0]] = -0.008
        self.data.qpos[self.model.joint("gripper_right_finger").qposadr[0]] = 0.008
        self.data.ctrl[self.gripper] = -5
        mujoco.mj_forward(self.model, self.data)
        self.approach_offset = None if approach_offset is None else np.asarray(approach_offset, dtype=float)
        if self.approach_offset is not None and (self.approach_offset.shape != (2,) or not np.isfinite(self.approach_offset).all() or np.linalg.norm(self.approach_offset) > .008001):
            raise ValueError("Approach offset must be a finite XY vector with length at most 8 mm")
        self.viewer = viewer
        self.steps_per_tick = round(1./FPS/self.model.opt.timestep)
        self.model.opt.timestep = 1./FPS/self.steps_per_tick
        self.dt = 1./FPS
        self.tick_callback = None

    def ik(self, xyz, initial=None):
        """Damped differential IK, controlling only the six arm joints."""
        q = self.data.qpos[self.qids].copy() if initial is None else initial.copy()
        d = self.ik_data
        d.qpos[:] = self.data.qpos
        jp = np.zeros((3, self.model.nv))
        jr = np.zeros_like(jp)
        for _ in range(500):
            d.qpos[self.qids] = q
            mujoco.mj_forward(self.model, d)
            pos_error = np.asarray(xyz) - d.site_xpos[self.site]
            relative = DOWN @ d.site_xmat[self.site].reshape(3, 3).T
            quat = np.zeros(4)
            rot_error = np.zeros(3)
            mujoco.mju_mat2Quat(quat, relative.ravel())
            mujoco.mju_quat2Vel(rot_error, quat, 1.)
            if np.linalg.norm(pos_error) < 0.00015 and np.linalg.norm(rot_error) < 0.002:
                return q
            mujoco.mj_jacSite(self.model, d, jp, jr, self.site)
            jac = np.vstack([jp[:, self.dofs], 0.2 * jr[:, self.dofs]])
            error = np.r_[pos_error, 0.2 * rot_error]
            delta = jac.T @ np.linalg.solve(jac @ jac.T + 1e-5*np.eye(6), error)
            delta *= min(1., 0.12 / max(np.max(np.abs(delta)), 1e-9))
            q = np.clip(q + delta, self.limits[:, 0] + 1e-5, self.limits[:, 1] - 1e-5)
        raise RuntimeError(f"IK failed for {xyz}: position error {np.linalg.norm(pos_error):.4f} m")

    def tick(self):
        start = time.monotonic()
        if self.viewer is not None and not self.viewer.is_running():
            raise KeyboardInterrupt
        # Save the observation BEFORE executing its paired control action.
        if self.tick_callback:
            self.tick_callback(self)
        for _ in range(self.steps_per_tick):
            mujoco.mj_step(self.model, self.data)
        if not np.isfinite(self.data.qpos).all():
            raise RuntimeError("Non-finite physics state")
        if self.viewer is not None:
            self.viewer.sync()
            time.sleep(max(0, self.dt - (time.monotonic()-start)))

    def hold(self, duration):
        for _ in range(max(1, round(duration/self.dt))):
            self.tick()

    def move(self, xyz, duration=1.5):
        q1 = self.ik(xyz, self.data.ctrl[:6].copy())
        self.move_joints(q1, duration)

    def move_joints(self, q1, duration=1.5):
        """Smoothly reach a joint target through simulated motor control."""
        q0 = self.data.ctrl[:6].copy()
        n = max(1, round(duration/self.dt))
        for i in range(1, n+1):
            t = i/n
            alpha = t*t*(3-2*t)
            self.data.ctrl[:6] = q0 + alpha*(q1-q0)
            self.tick()
        self.hold(0.35)

    def grip(self, closed):
        self.data.ctrl[self.gripper] = 10 if closed else -5
        self.hold(0.7)

    def run(self):
        self.hold(0.5)
        results = []
        for name in COLORS:
            cube = self.data.body(f"cube_{name}").xpos.copy()
            target = self.model.geom(f"target_{name}").pos.copy()
            print(f"{name}: approach", flush=True)
            self.grip(False)
            if self.approach_offset is None:
                self.move([cube[0], cube[1], SETTINGS["motion"]["lift_z"]], 2.)
                self.move([cube[0], cube[1], SETTINGS["motion"]["grasp_z"]], 1.4)
            else:
                # Explicit expert-only correction, before contact and closing.
                # This does not claim recovery from a failed physical grasp.
                offset = self.approach_offset
                self.move([cube[0]+offset[0], cube[1]+offset[1], SETTINGS["motion"]["lift_z"]], 2.)
                self.move([cube[0]+offset[0], cube[1]+offset[1], .04], 1.)
                current_cube = self.data.body(f"cube_{name}").xpos.copy()
                self.move([current_cube[0], current_cube[1], .04], .8)
                self.move([current_cube[0], current_cube[1], SETTINGS["motion"]["grasp_z"]], 1.)
            self.grip(True)
            self.move([cube[0], cube[1], SETTINGS["motion"]["lift_z"]], 1.5)
            lifted = self.data.body(f"cube_{name}").xpos[2] > SETTINGS["success"]["lifted_z"]
            print(f"{name}: lifted={lifted}", flush=True)
            if not lifted:
                raise RuntimeError(f"Grasp failed: {name}. No demonstration saved.")
            self.move([target[0], target[1], SETTINGS["motion"]["lift_z"]], 2.)
            self.move([target[0], target[1], SETTINGS["motion"]["place_z"]], 1.4)
            self.grip(False)
            self.move([target[0], target[1], SETTINGS["motion"]["lift_z"]], 1.2)
            self.hold(0.4)
            p = self.data.body(f"cube_{name}").xpos.copy()
            good = np.linalg.norm(p[:2]-target[:2]) < SETTINGS["success"]["xy_tolerance"] and abs(p[2]-SETTINGS["cube_half_size"]) < SETTINGS["success"]["z_tolerance"]
            print(f"{name}: placed={good}, position={p.round(4)}", flush=True)
            results.append(bool(good))
        print("Returning to the initial pose", flush=True)
        self.grip(False)
        tip = self.data.site_xpos[self.site].copy()
        self.move([tip[0], tip[1], SETTINGS["motion"]["return_clearance_z"]], 1.)
        self.move_joints(HOME, 3.)
        self.hold(1.)
        home_error = float(np.max(np.abs(self.data.qpos[self.qids] - HOME)))
        results.append(home_error < SETTINGS["success"]["home_tolerance"])
        print(f"Home pose error: {home_error:.5f} rad", flush=True)
        for name in COLORS:
            p = self.data.body(f"cube_{name}").xpos
            t = self.model.geom(f"target_{name}").pos
            results.append(bool(np.linalg.norm(p[:2]-t[:2]) < SETTINGS["success"]["xy_tolerance"] and abs(p[2]-SETTINGS["cube_half_size"]) < SETTINGS["success"]["z_tolerance"]))
        success = all(results)
        print(f"SUCCESS={success}", flush=True)
        return success


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--headless", action="store_true", help="Test physics without a window")
    parser.add_argument("--approach-offset-mm", type=float, nargs=2, metavar=("DX", "DY"), help="Expert-only pre-grasp correction; XY offset length at most 8 mm")
    args = parser.parse_args()
    offset = None if args.approach_offset_mm is None else np.asarray(args.approach_offset_mm)/1000
    if offset is not None and (not np.isfinite(offset).all() or np.linalg.norm(offset) > .008001):
        parser.error("Offset must be finite and at most 8 mm long")
    expert = Demonstrator(args.seed, approach_offset=offset)
    context = nullcontext(None) if args.headless else mujoco.viewer.launch_passive(expert.model, expert.data, show_left_ui=False, show_right_ui=False)
    with context as viewer:
        expert.viewer = viewer
        if viewer is not None:
            viewer.cam.lookat[:] = [0.15, 0, 0.30]
            viewer.cam.distance = 1.45
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -25
        try:
            success = expert.run()
            if viewer is not None:
                print("Finished. Close the window to exit.", flush=True)
                while viewer.is_running():
                    expert.tick()
        except KeyboardInterrupt:
            return
        if not success:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
