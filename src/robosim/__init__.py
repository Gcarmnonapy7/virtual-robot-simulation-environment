"""robosim: simulate and train robots with MuJoCo + Gymnasium + Stable-Baselines3.

Importing this package registers the custom environments with Gymnasium.
"""
import os

# Headless rendering by default (servers, CI, containers). Override with MUJOCO_GL=glfw locally.
os.environ.setdefault("MUJOCO_GL", "egl")

from robosim.envs import register_envs  # noqa: E402

register_envs()

__version__ = "0.1.0"
