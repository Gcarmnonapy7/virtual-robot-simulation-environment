import numpy as np
from gymnasium.utils.env_checker import check_env

from robosim.envs.manipulator import PickPlaceEnv
from robosim.expert import expert_action, gripper_down_ik
from robosim.imitation import main as imitate
from robosim.vision import CubeTracker


def rollout(env, seed, tracker=False):
    """Drive with the expert. With tracker=True, return the tracker's worst cube error too."""
    env.reset(seed=seed)
    track = CubeTracker(env, env.cube_pos[:2], env.cube_yaw)
    worst, max_height, done = 0.0, 0.0, False
    while not done:
        *_, done, info = env.step(expert_action(env))
        max_height = max(max_height, env.cube_pos[2])
        if tracker:
            worst = max(worst, np.linalg.norm(track.update()[0] - env.cube_pos))
    return info["is_success"], max_height, worst


def test_env_passes_checker():
    check_env(PickPlaceEnv(), skip_render_check=True)


def test_exact_ik_matches_the_model():
    env = PickPlaceEnv()
    for p in [(0.2, 0.05, 0.0125), (0.14, -0.1, 0.0725), (0.22, 0.0, 0.0725)]:
        q = gripper_down_ik(*p)
        assert np.all((q >= env.arm_low) & (q <= env.arm_high))
        np.testing.assert_allclose(env.forward_kinematics(q), p, atol=1e-6)


def test_doing_nothing_fails():
    env = PickPlaceEnv()
    env.reset(seed=0)
    for _ in range(env.max_steps):
        *_, info = env.step(np.zeros(6))
    assert not info["is_success"]


def test_expert_lifts_and_places_the_cube():
    env = PickPlaceEnv()
    for seed in range(8):
        success, height, _ = rollout(env, seed)
        assert success and height > 0.04


def test_tracker_follows_the_cube_without_seeing_it():
    env = PickPlaceEnv()
    for seed in range(4):
        assert rollout(env, seed, tracker=True)[2] < 0.02


def test_servo_strength_randomization_keeps_joint_angles_calibrated():
    env = PickPlaceEnv(domain_randomization=True)
    env.reset(seed=0)
    gain, bias = env.model.actuator_gainprm[:, 0], env.model.actuator_biasprm[:, 1]
    np.testing.assert_allclose(gain, -bias)  # otherwise a servo would settle at the wrong angle
    assert not np.allclose(gain, env._nominal_gain)


def test_imitation_pipeline_runs(tmp_path):
    imitate(["--out", str(tmp_path / "run"), "--rounds", "2", "--episodes", "2",
             "--fit-steps", "20", "--eval-episodes", "1"])
    assert (tmp_path / "run" / "best_model.zip").exists()
