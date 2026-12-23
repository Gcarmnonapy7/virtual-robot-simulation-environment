"""Reacher: move a 2-joint arm's fingertip onto a randomly placed target."""
import numpy as np
from gymnasium import spaces

from robosim.envs.base import MujocoRobotEnv


class ReacherEnv(MujocoRobotEnv):
    """
    Observation (8): cos(q) x2, sin(q) x2, joint velocities x2, fingertip-to-target vector x2.
    Action (2): normalized motor torques in [-1, 1].
    Reward: -10 * distance - 0.01 * |action|^2, plus +1 on each step within `success_radius`.
    """

    def __init__(self, success_radius: float = 0.015, **kwargs):
        kwargs.setdefault("camera", "top")
        super().__init__("reacher_arm.xml", **kwargs)
        self.success_radius = success_radius
        self._tip = self.model.site("fingertip").id
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(8,), dtype=np.float32)

    def _tip_to_target(self) -> np.ndarray:
        return self.data.site_xpos[self._tip][:2] - self.data.mocap_pos[0][:2]

    def _reset_task(self):
        self.data.qpos[:] = self.np_random.uniform(-np.pi, np.pi, 2) * [1.0, 0.8]
        radius = self.np_random.uniform(0.05, 0.21)  # reachable ring (links are .12 + .11)
        angle = self.np_random.uniform(-np.pi, np.pi)
        self.data.mocap_pos[0] = [radius * np.cos(angle), radius * np.sin(angle), 0.04]

    def _get_obs(self):
        q, qd = self.data.qpos, self.data.qvel
        return np.concatenate(
            [np.cos(q), np.sin(q), qd * 0.1, self._tip_to_target() * 10]
        ).astype(np.float32)

    def _compute_reward(self, action):
        dist = float(np.linalg.norm(self._tip_to_target()))
        success = dist < self.success_radius
        reward = -10 * dist - 0.01 * float(np.sum(np.square(action))) + (1.0 if success else 0.0)
        return reward, False, {"distance": dist, "is_success": success}
