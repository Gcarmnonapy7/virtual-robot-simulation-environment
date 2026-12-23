"""Reusable base class for MuJoCo robot environments.

To add a new robot:
  1. Put its MJCF model in src/robosim/assets/<name>.xml
  2. Subclass MujocoRobotEnv and implement _reset_task, _get_obs and _compute_reward
  3. Register it in robosim/envs/__init__.py and add a config in configs/
"""
from __future__ import annotations

from importlib import resources

import gymnasium as gym
import mujoco
import numpy as np


class MujocoRobotEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 25}

    def __init__(
        self,
        model_file: str,
        frame_skip: int = 4,
        max_steps: int = 200,
        render_mode: str | None = None,
        camera: str | int = -1,
        width: int = 640,
        height: int = 480,
        domain_randomization: bool = False,
    ):
        xml = resources.files("robosim.assets").joinpath(model_file).read_text()
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.frame_skip = frame_skip
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.camera = camera
        self.width, self.height = width, height
        self.domain_randomization = domain_randomization
        self._renderer = None
        self._steps = 0

        # Nominal physical parameters, so randomization never drifts.
        self._nominal_damping = self.model.dof_damping.copy()
        self._nominal_mass = self.model.body_mass.copy()
        self._nominal_gear = self.model.actuator_gear[:, 0].copy()
        self._nominal_gain = self.model.actuator_gainprm[:, 0].copy()
        self._nominal_bias = self.model.actuator_biasprm[:, 1:3].copy()

        lo, hi = self.model.actuator_ctrlrange.T
        self.action_space = gym.spaces.Box(lo.astype(np.float32), hi.astype(np.float32))
        self.metadata = {**self.metadata, "render_fps": int(round(1 / self.dt))}

    @property
    def dt(self) -> float:
        return self.model.opt.timestep * self.frame_skip

    # Subclasses implement these.
    def _reset_task(self) -> None:
        raise NotImplementedError

    def _get_obs(self) -> np.ndarray:
        raise NotImplementedError

    def _compute_reward(self, action: np.ndarray) -> tuple[float, bool, dict]:
        """Return (reward, terminated, info)."""
        raise NotImplementedError

    def _apply_action(self, action: np.ndarray) -> None:
        """Map a policy action to actuator controls. Default: action is the control."""
        self.data.ctrl[:] = action

    # Gymnasium API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        if self.domain_randomization:
            self._randomize_physics()
        self._reset_task()
        mujoco.mj_forward(self.model, self.data)
        self._steps = 0
        return self._get_obs(), {}

    def step(self, action):
        action = np.clip(action, self.action_space.low, self.action_space.high)
        self._apply_action(action)
        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
        self._steps += 1
        reward, terminated, info = self._compute_reward(action)
        truncated = self._steps >= self.max_steps
        return self._get_obs(), float(reward), terminated, truncated, info

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, self.height, self.width)
        self._renderer.update_scene(self.data, camera=self.camera)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # Sim-to-real helper: perturb physics each episode so policies don't overfit the simulator.
    def _randomize_physics(self, scale: float = 0.2):
        u = lambda n: self.np_random.uniform(1 - scale, 1 + scale, n)  # noqa: E731
        self.model.dof_damping[:] = self._nominal_damping * u(self.model.nv)
        self.model.body_mass[:] = self._nominal_mass * u(self.model.nbody)
        # Motors: vary strength. Position servos: vary stiffness, since gear would shift their angles.
        servo = self._nominal_bias[:, 0] != 0
        strength = u(self.model.nu)
        self.model.actuator_gear[:, 0] = self._nominal_gear * np.where(servo, 1.0, strength)
        self.model.actuator_gainprm[:, 0] = self._nominal_gain * np.where(servo, strength, 1.0)
        self.model.actuator_biasprm[:, 1:3] = self._nominal_bias * np.where(servo, strength, 1.0)[:, None]
