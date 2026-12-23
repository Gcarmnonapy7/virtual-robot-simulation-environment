"""A reactive pick-and-place expert: it looks only at the current state, never at a clock.

That makes it usable as a teacher. It can say what to do from any state, including the ones a
half-trained policy gets itself into, which is what DAgger (see imitation.py) needs.
"""
from __future__ import annotations

import numpy as np

from robosim.envs.manipulator import PickPlaceEnv

# Arm geometry, from manipulator_5dof.xml.
SHOULDER_Z = 0.098
UPPER = np.hypot(0.024, 0.128)
UPPER_ANGLE = np.arctan2(0.128, 0.024)
FOREARM = 0.124
WRIST_TO_TCP = 0.128

Z_GRASP, Z_HOVER = 0.0125, 0.0725


def gripper_down_ik(x: float, y: float, z: float, roll: float = 0.0) -> np.ndarray:
    """Exact joint angles that put the TCP at (x, y, z) with the gripper pointing straight down."""
    r, h = np.hypot(x, y), z + WRIST_TO_TCP - SHOULDER_Z
    dist = np.clip(np.hypot(r, h), 1e-6, UPPER + FOREARM - 1e-6)
    cos_a = (UPPER**2 + dist**2 - FOREARM**2) / (2 * UPPER * dist)
    upper = np.arctan2(h, r) + np.arccos(np.clip(cos_a, -1, 1))  # elbow up
    forearm = np.arctan2(h - UPPER * np.sin(upper), r - UPPER * np.cos(upper))
    j2 = UPPER_ANGLE - upper
    j3 = -forearm - j2
    return np.array([np.arctan2(y, x), j2, j3, np.pi / 2 - j2 - j3, roll])


def _blend(x: float, start: float, end: float) -> float:
    """0 at start, 1 at end, linear between. Smooth transitions are easier to imitate than switches."""
    return float(np.clip((x - start) / (end - start), 0.0, 1.0))


def expert_action(env: PickPlaceEnv) -> np.ndarray:
    cube, tcp, place = env.cube_pos, env.tcp_pos, env.place_xy
    finger = env.data.qpos[env.finger_qpos]
    ctrl = env.data.ctrl[env.arm_ctrl]
    lift = Z_HOVER - Z_GRASP
    cube_to_place = np.linalg.norm(place - cube[:2])
    holding = np.linalg.norm(cube - tcp) < 0.016 and finger > 0.0122  # fingers stop at 0.0135 on the cube

    # Turn the wrist to the cube faces nearest its *current* angle. Measuring from the current angle
    # matters: for a cube at 45 degrees left and right are equally good, and a policy that averages
    # the two gets stuck in between. This way any small turn settles the choice.
    roll = np.arctan2(cube[1], cube[0]) - env.cube_yaw
    pick_roll = roll - np.round((roll - ctrl[4]) / (np.pi / 2)) * np.pi / 2

    if cube_to_place < 0.009 and cube[2] < 0.018:
        # Placed: open, and rise as the fingers clear the cube. Staying off the table matters,
        # because fingertips pressed into it jam.
        opened = _blend(finger, 0.007, 0.003)
        goal = gripper_down_ik(*tcp[:2], Z_GRASP + 0.002 + lift * opened, ctrl[4])
        close = -1.0
    elif holding:
        # Lift, then carry, then lower as the *cube* (not the gripper) nears the spot.
        raised = _blend(tcp[2], Z_GRASP + 0.015, Z_GRASP + 0.035)
        near = cube_to_place < 0.02
        xy = tcp[:2] + (place - cube[:2]) * (1.0 if near else raised)
        z = Z_GRASP + 0.002 + lift * _blend(cube_to_place, 0.004, 0.02)
        goal = gripper_down_ik(*xy, z, ctrl[4] * (1 - raised))
        close = 1.0
    else:
        # Funnel: the better the gripper is lined up with the cube, the lower it goes.
        away = max(np.linalg.norm(tcp[:2] - cube[:2]), 0.06 * abs(ctrl[4] - pick_roll))
        z = cube[2] + lift * _blend(away, 0.005, 0.02)
        goal = gripper_down_ik(*cube[:2], z, pick_roll)
        # Close once down around the cube, open otherwise.
        close = 1.0 - 2.0 * max(_blend(tcp[2] - cube[2], 0.004, 0.010), _blend(away, 0.009, 0.015))

    step = 0.4 * (goal - ctrl) / env.max_delta
    step /= max(1.0, np.abs(step).max())  # keep the direction when limiting speed
    return np.append(step, close).astype(np.float32)
