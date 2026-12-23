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


def test_no_collisions_at_reset():
    """Regression: link1 used to sit inside the base geom, jamming the shoulder."""
    env = ReacherEnv()
    for seed in range(5):
        env.reset(seed=seed)
        assert env.data.ncon == 0


def test_joint_limits_are_radians():
    """Regression: MJCF defaults to degrees, which locked the elbow at ±2.8°."""
    env = ReacherEnv()
    np.testing.assert_allclose(env.model.jnt_range[1], [-2.8, 2.8])


def test_task_is_solvable_by_simple_controller():
    """A Jacobian-transpose controller should reach most targets: proves the task is learnable."""
    import mujoco

    env = ReacherEnv()
    successes = []
    for seed in range(10):
        env.reset(seed=1000 + seed)
        for _ in range(200):
            jac = np.zeros((3, 2))
            mujoco.mj_jacSite(env.model, env.data, jac, None, env._tip)
            action = np.clip(jac[:2].T @ (-200 * env._tip_to_target()) - 0.05 * env.data.qvel, -1, 1)
            *_, info = env.step(action)
        successes.append(info["is_success"])
    assert np.mean(successes) >= 0.8
