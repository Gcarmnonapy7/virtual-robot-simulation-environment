import gymnasium as gym

from robosim.envs.base import MujocoRobotEnv
from robosim.envs.reacher import ReacherEnv

__all__ = ["MujocoRobotEnv", "ReacherEnv", "register_envs"]


def register_envs():
    if "robosim/Reacher-v0" not in gym.registry:
        gym.register(id="robosim/Reacher-v0", entry_point="robosim.envs.reacher:ReacherEnv")
