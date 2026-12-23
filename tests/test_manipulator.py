import gymnasium as gym
import numpy as np
from gymnasium.utils.env_checker import check_env

import robosim  # noqa: F401
from robosim.control import grasp_orientation, run_pick_place, solve_ik
from robosim.envs.manipulator import HOME, ManipulatorEnv, ManipulatorReachEnv


def test_joint_limits_are_radians():
    env = ManipulatorEnv()
    assert env.model.jnt_range[env.model.joint("j1").id][1] > 3.0  # ±3.1 rad, not ±3.1°


def test_arm_does_not_touch_anything_at_home():
    env = ManipulatorEnv()
    env.reset(seed=0)
    names = {(env.model.geom(c.geom1).name, env.model.geom(c.geom2).name) for c in env.data.contact[:env.data.ncon]}
    assert names <= {("floor", "cube")}


def test_servos_hold_home_pose_against_gravity():
    env = ManipulatorEnv()
    env.reset(seed=0)
    for _ in range(50):
        env.step(env.data.ctrl.copy())
    np.testing.assert_allclose(env.data.qpos[env.arm_qpos], HOME, atol=0.03)


def test_ik_reaches_table_points_with_gripper_down():
    env = ManipulatorEnv()
    for xyz in [(0.2, 0.0, 0.0125), (0.15, 0.1, 0.0125), (0.14, -0.15, 0.05)]:
        _, err = solve_ik(env, np.array(xyz), grasp_orientation(np.arctan2(xyz[1], xyz[0]) + np.pi / 2))
        assert err < 1e-3


def test_scripted_pick_and_place_lifts_and_places_cube():
    results = [run_pick_place(seed=s)[0] for s in range(3)]
    assert all(results)


def test_reach_env_passes_checker_and_is_solvable():
    check_env(ManipulatorReachEnv(), skip_render_check=True)
    env = gym.make("robosim/ManipulatorReach-v0").unwrapped
    successes = []
    for seed in range(5):
        env.reset(seed=seed)
        q_goal, _ = solve_ik(env, env.data.mocap_pos[0].copy(), q0=env.data.qpos[env.arm_qpos])
        for _ in range(env.max_steps):
            delta = (q_goal - env.data.ctrl[env.arm_ctrl]) / env.max_delta
            *_, info = env.step(np.clip(delta, -1, 1))
        successes.append(info["is_success"])
    assert np.mean(successes) >= 0.8
