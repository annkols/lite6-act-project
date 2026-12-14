"""Cartesian action adapter. No cube/target positions or task trajectory are used."""
import numpy as np
import mujoco


def joint_target_to_cartesian(robot, action):
    action=np.asarray(action,dtype=float)
    if action.shape!=(7,) or not np.isfinite(action).all():
        raise ValueError("Expected seven finite joint-control values")
    robot.ik_data.qpos[:]=robot.data.qpos
    robot.ik_data.qpos[robot.qids]=action[:6]
    mujoco.mj_forward(robot.model,robot.ik_data)
    return np.r_[robot.ik_data.site_xpos[robot.site].copy(),action[6]]


class CartesianController:
    def __init__(self,robot,gripper_mode="continuous"):
        if gripper_mode not in ("continuous","binary_sign"):raise ValueError("Unknown gripper mode")
        self.gripper_mode=gripper_mode
        self.robot=robot
        self.projected_actions=0

    def apply(self,action):
        action=np.asarray(action,dtype=float)
        if action.shape!=(4,) or not np.isfinite(action).all():
            raise ValueError("Cartesian action must contain finite x,y,z and gripper force")
        # Bounds constrain commanded tip coordinates, not complete collision safety.
        xyz=np.clip(action[:3],[-.4,-.4,.003],[.4,.4,.5])
        radius=np.linalg.norm(xyz[:2])
        if radius>.45:xyz[:2]*=.45/radius
        projected=not np.allclose(xyz,action[:3],rtol=0,atol=1e-10)
        self.projected_actions+=int(projected)
        q=self.robot.ik(xyz,initial=self.robot.data.ctrl[:6].copy())
        self.robot.data.ctrl[:6]=q
        force=(10. if action[3]>0 else -5.) if self.gripper_mode=="binary_sign" else np.clip(action[3],-10,10)
        self.robot.data.ctrl[self.robot.gripper]=force
        return xyz
