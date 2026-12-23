"""Desktop 5-DOF manipulator with a parallel gripper.

Joints: j1 base yaw, j2 shoulder, j3 elbow, j4 wrist pitch, j5 wrist roll, plus the gripper.
All are position servos, so actions are joint-angle targets, as on a real servo arm.

Environments:
  robosim/ManipulatorReach-v0  move the gripper tip (TCP) to a random 3D point
"""
from __future__ import annotations

import mujoco
import numpy as np
from gymnasium import spaces

from robosim.envs.base import MujocoRobotEnv

ARM_JOINTS = ("j1", "j2", "j3", "j4", "j5")
HOME = np.array([0.0, -0.5, 0.9, 0.9, 0.0])  # elbow up, gripper pointing down and forward
GRIPPER_OPEN, GRIPPER_CLOSED = 0.0, 0.024


class ManipulatorEnv(MujocoRobotEnv):
    """Shared model handles and helpers. Subclasses define the task."""

    def __init__(self, **kwargs):
        kwargs.setdefault("camera", "three_quarter")
        kwargs.setdefault("frame_skip", 20)  # 2 ms physics, 25 Hz control
        super().__init__("manipulator_5dof.xml", **kwargs)
        m = self.model
        self.arm_qpos = np.array([m.joint(j).qposadr[0] for j in ARM_JOINTS])
        self.arm_qvel = np.array([m.joint(j).dofadr[0] for j in ARM_JOINTS])
        self.arm_ctrl = np.array([m.actuator(j).id for j in ARM_JOINTS])
        self.gripper_ctrl = m.actuator("gripper").id
        self.arm_low, self.arm_high = m.actuator_ctrlrange[self.arm_ctrl].T
        self.tcp = m.site("tcp").id
        self.cube_qpos = m.joint("cube").qposadr[0]
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(m.nq + m.nv,), dtype=np.float64)

    # Defaults so the bare arm can be driven directly (e.g. by robosim.control).
    def _reset_task(self):
        self.set_arm(HOME)

    def _get_obs(self):
        return np.concatenate([self.data.qpos, self.data.qvel])

    def _compute_reward(self, action):
        return 0.0, False, {}

    @property
    def tcp_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.tcp].copy()

    @property
    def cube_pos(self) -> np.ndarray:
        return self.data.qpos[self.cube_qpos:self.cube_qpos + 3].copy()

    def set_arm(self, q: np.ndarray, gripper: float = GRIPPER_OPEN) -> None:
        """Teleport the arm to q and set the servo targets to match (for resets)."""
        self.data.qpos[self.arm_qpos] = q
        self.data.ctrl[self.arm_ctrl] = q
        self.data.ctrl[self.gripper_ctrl] = gripper

    def place_cube(self, xy, yaw: float = 0.0) -> None:
        a = self.cube_qpos
        self.data.qpos[a:a + 3] = [xy[0], xy[1], 0.0125]
        self.data.qpos[a + 3:a + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        v = self.model.joint("cube").dofadr[0]
        self.data.qvel[v:v + 6] = 0

    def forward_kinematics(self, q: np.ndarray) -> np.ndarray:
        """TCP position for arm joint angles q (does not disturb the simulation)."""
        d = mujoco.MjData(self.model)
        d.qpos[self.arm_qpos] = q
        mujoco.mj_kinematics(self.model, d)
        return d.site_xpos[self.tcp].copy()


class ManipulatorReachEnv(ManipulatorEnv):
    """
    Observation (16): arm joint angles (5), joint velocities (5), TCP position (3), TCP-to-target (3).
    Action (5): change in each arm joint's servo target, scaled to at most `max_delta` rad per step.
    Reward: -10 * distance, plus +1 per step within `success_radius`.
    Targets are random reachable points: the TCP position of a random joint configuration.
    """

    def __init__(self, success_radius: float = 0.01, max_delta: float = 0.06, **kwargs):
        kwargs.setdefault("max_steps", 150)
        super().__init__(**kwargs)
        self.success_radius = success_radius
        self.max_delta = max_delta
        self.action_space = spaces.Box(-1.0, 1.0, shape=(5,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(16,), dtype=np.float32)

    def _sample_target(self) -> np.ndarray:
        while True:
            q = self.np_random.uniform(self.arm_low, self.arm_high) * [0.8, 0.6, 0.6, 0.6, 0]
            p = self.forward_kinematics(q)
            if p[2] > 0.04 and np.linalg.norm(p[:2]) > 0.08:  # above the table, clear of the base
                return p

    def _reset_task(self):
        q = HOME + self.np_random.uniform(-0.2, 0.2, 5)
        self.set_arm(q)
        self.place_cube([0.6, 0.6])  # out of the way for reaching
        self.data.mocap_pos[0] = self._sample_target()

    def _apply_action(self, action):
        target = self.data.ctrl[self.arm_ctrl] + action * self.max_delta
        self.data.ctrl[self.arm_ctrl] = np.clip(target, self.arm_low, self.arm_high)

    def _get_obs(self):
        tcp = self.tcp_pos
        return np.concatenate([
            self.data.qpos[self.arm_qpos], self.data.qvel[self.arm_qvel] * 0.1,
            tcp, (self.data.mocap_pos[0] - tcp) * 10,
        ]).astype(np.float32)

    def _compute_reward(self, action):
        dist = float(np.linalg.norm(self.data.mocap_pos[0] - self.tcp_pos))
        success = dist < self.success_radius
        reward = -10 * dist - 0.01 * float(np.sum(np.square(action))) + (1.0 if success else 0.0)
        return reward, False, {"distance": dist, "is_success": success}
