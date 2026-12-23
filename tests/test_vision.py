import numpy as np

from robosim.envs.manipulator import PickPlaceEnv
from robosim.vision import SIZE, CubeFinder, Eye


def test_camera_sees_the_cube_where_projection_says():
    """The blue cube must be at its projected pixel, unblocked by the arm: training labels rely on it."""
    env = PickPlaceEnv()
    eye = Eye(env)
    for seed in range(5):
        env.reset(seed=seed)
        image = eye.look().astype(int)
        u, v = ((eye.project(env.cube_pos) + 1) / 2 * SIZE).astype(int)
        red, _, blue = image[v, u]
        assert blue - red > 60


def test_randomized_look_leaves_the_scene_unchanged():
    env = PickPlaceEnv()
    eye = Eye(env)
    env.reset(seed=0)
    before = eye.look()
    eye.look(np.random.default_rng(0))
    np.testing.assert_array_equal(before, eye.look())


def test_cube_finder_returns_a_pose():
    xy, yaw = CubeFinder().locate(np.zeros((SIZE, SIZE, 3), np.uint8))
    assert xy.shape == (2,) and abs(yaw) <= np.pi / 4
