import gymnasium as gym
import numpy as np
from gymnasium.utils.env_checker import check_env

import robosim  # noqa: F401
from robosim.envs import ReacherEnv


def test_passes_gymnasium_checker():
    check_env(ReacherEnv(), skip_render_check=True)


def test_reset_is_deterministic_with_seed():
    a, b = gym.make("robosim/Reacher-v0"), gym.make("robosim/Reacher-v0")
    np.testing.assert_array_equal(a.reset(seed=3)[0], b.reset(seed=3)[0])


def test_episode_truncates_at_max_steps():
    env = gym.make("robosim/Reacher-v0", max_steps=10)
    env.reset(seed=0)
    for i in range(10):
        *_, terminated, truncated, _ = env.step(env.action_space.sample())
    assert truncated and not terminated


def test_reward_higher_at_target():
    env = ReacherEnv()
    env.reset(seed=0)
    far, _, _ = env._compute_reward(np.zeros(2))
    env.data.mocap_pos[0][:2] = env.data.site_xpos[env._tip][:2]
    near, _, info = env._compute_reward(np.zeros(2))
    assert near > far and info["is_success"]


def test_domain_randomization_changes_and_restores_physics():
    env = ReacherEnv(domain_randomization=True)
    env.reset(seed=0)
    m1 = env.model.body_mass.copy()
    env.reset(seed=1)
    assert not np.allclose(m1, env.model.body_mass)
    ratio = env.model.body_mass[1:] / env._nominal_mass[1:]
    assert np.all((ratio >= 0.8) & (ratio <= 1.2))


def test_render_rgb_array():
    env = gym.make("robosim/Reacher-v0", render_mode="rgb_array", width=64, height=48)
    env.reset(seed=0)
    assert env.render().shape == (48, 64, 3)
