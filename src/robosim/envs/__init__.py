import gymnasium as gym

from robosim.envs.base import MujocoRobotEnv
from robosim.envs.manipulator import ManipulatorEnv, ManipulatorReachEnv, PickPlaceEnv
from robosim.envs.reacher import ReacherEnv

__all__ = ["MujocoRobotEnv", "ReacherEnv", "ManipulatorEnv", "ManipulatorReachEnv", "PickPlaceEnv",
           "register_envs"]


def register_envs():
    if "robosim/Reacher-v0" not in gym.registry:
        gym.register(id="robosim/Reacher-v0", entry_point="robosim.envs.reacher:ReacherEnv")
    if "robosim/ManipulatorReach-v0" not in gym.registry:
        gym.register(id="robosim/ManipulatorReach-v0", entry_point="robosim.envs.manipulator:ManipulatorReachEnv")
    if "robosim/PickPlace-v0" not in gym.registry:
        gym.register(id="robosim/PickPlace-v0", entry_point="robosim.envs.manipulator:PickPlaceEnv")
