"""Classical control for the manipulator: inverse kinematics and a scripted pick-and-place.

Useful as a baseline to compare learned policies against, and to check that a task is solvable.

  robosim-pick-demo --video videos/pick_place.mp4
"""
from __future__ import annotations

import argparse
from pathlib import Path

import imageio
import mujoco
import numpy as np

import robosim  # noqa: F401
from robosim.envs.manipulator import GRIPPER_CLOSED, GRIPPER_OPEN, HOME, ManipulatorEnv


def grasp_orientation(yaw: float) -> np.ndarray:
    """Rotation with the gripper pointing straight down, fingers closing along `yaw`."""
    x = np.array([0.0, 0.0, -1.0])                      # approach direction
    y = np.array([np.cos(yaw), np.sin(yaw), 0.0])      # finger closing axis
    return np.column_stack([x, y, np.cross(x, y)])


def solve_ik(env: ManipulatorEnv, pos, rot=None, q0=None, iters=300, tol=1e-4, rot_weight=0.1):
    """Damped least-squares IK for the TCP. Returns (joint angles, position error in m)."""
    m = env.model
    d = mujoco.MjData(m)
    q = np.array(HOME if q0 is None else q0, dtype=float)
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for _ in range(iters):
        d.qpos[env.arm_qpos] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        err_p = pos - d.site_xpos[env.tcp]
        errs, jacs = [err_p], []
        mujoco.mj_jacSite(m, d, jacp, jacr, env.tcp)
        jacs.append(jacp[:, env.arm_qvel])
        if rot is not None:
            cur = d.site_xmat[env.tcp].reshape(3, 3)
            err_r = 0.5 * sum(np.cross(cur[:, i], rot[:, i]) for i in range(3))
            errs.append(rot_weight * err_r)
            jacs.append(rot_weight * jacr[:, env.arm_qvel])
        e, J = np.concatenate(errs), np.vstack(jacs)
        if np.linalg.norm(err_p) < tol and (rot is None or np.linalg.norm(errs[1]) < tol):
            break
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(len(e)), e)
        q = np.clip(q + np.clip(dq, -0.2, 0.2), env.arm_low, env.arm_high)
    d.qpos[env.arm_qpos] = q
    mujoco.mj_kinematics(m, d)
    return q, float(np.linalg.norm(pos - d.site_xpos[env.tcp]))


class PickPlaceScript:
    """Waypoint controller: hover, descend, grasp, lift, carry, lower, release, retreat."""

    def __init__(self, env: ManipulatorEnv, pick_xy, place_xy, cube_yaw=0.0, hover=0.06):
        self.env = env
        yaw = np.arctan2(pick_xy[1], pick_xy[0])
        # Fingers close across the cube: pick the cube face pair nearest the arm's own yaw.
        grip_yaw = cube_yaw + np.round((yaw + np.pi / 2 - cube_yaw) / (np.pi / 2)) * np.pi / 2
        rot_pick = grasp_orientation(grip_yaw)
        rot_place = grasp_orientation(np.arctan2(place_xy[1], place_xy[0]) + np.pi / 2)
        z_grasp, z_hover = 0.0125, 0.0125 + hover
        q = HOME
        self.waypoints = []  # (joint targets, gripper, seconds)
        for xyz, rot, grip, dur in [
            ((*pick_xy, z_hover), rot_pick, GRIPPER_OPEN, 1.2),
            ((*pick_xy, z_grasp), rot_pick, GRIPPER_OPEN, 0.8),
            ((*pick_xy, z_grasp), rot_pick, GRIPPER_CLOSED, 0.6),
            ((*pick_xy, z_hover), rot_pick, GRIPPER_CLOSED, 0.8),
            ((*place_xy, z_hover), rot_place, GRIPPER_CLOSED, 1.4),
            ((*place_xy, z_grasp + 0.003), rot_place, GRIPPER_CLOSED, 0.8),
            ((*place_xy, z_grasp + 0.003), rot_place, GRIPPER_OPEN, 0.5),
            ((*place_xy, z_hover), rot_place, GRIPPER_OPEN, 0.8),
        ]:
            q, err = solve_ik(env, np.array(xyz), rot, q0=q)
            if err > 0.005:
                raise ValueError(f"target {np.round(xyz, 3)} unreachable (IK error {err * 100:.1f} cm)")
            self.waypoints.append((q, grip, dur))

    def run(self, render=False):
        """Execute with smooth (cosine) interpolation between waypoints. Yields frames if render."""
        env = self.env
        q_prev = env.data.ctrl[env.arm_ctrl].copy()
        g_prev = env.data.ctrl[env.gripper_ctrl]
        for q, grip, dur in self.waypoints:
            n = max(1, int(dur / env.dt))
            for i in range(1, n + 1):
                s = 0.5 - 0.5 * np.cos(np.pi * i / n)
                env.data.ctrl[env.arm_ctrl] = q_prev + s * (q - q_prev)
                env.data.ctrl[env.gripper_ctrl] = g_prev + s * (grip - g_prev)
                mujoco.mj_step(env.model, env.data, nstep=env.frame_skip)
                if render:
                    yield env.render()
            q_prev, g_prev = q, grip


def run_pick_place(seed=0, render=False):
    """Random cube pose and place spot. Returns (success, placement error m, frames)."""
    env = ManipulatorEnv(render_mode="rgb_array" if render else None, width=960, height=720)
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)

    def random_xy():
        r, a = rng.uniform(0.14, 0.22), rng.uniform(-1.2, 1.2)
        return np.array([r * np.cos(a), r * np.sin(a)])

    pick = random_xy()
    place = random_xy()
    while np.linalg.norm(place - pick) < 0.08:
        place = random_xy()
    cube_yaw = rng.uniform(-0.6, 0.6)
    env.set_arm(HOME)
    env.place_cube(pick, cube_yaw)
    env.data.mocap_pos[0] = [*place, 0.001]  # marks the drop spot
    mujoco.mj_forward(env.model, env.data)
    for _ in range(25):  # let the cube settle
        mujoco.mj_step(env.model, env.data, nstep=env.frame_skip)

    frames = list(PickPlaceScript(env, pick, place, cube_yaw).run(render=render))
    for _ in range(15):
        mujoco.mj_step(env.model, env.data, nstep=env.frame_skip)
        if render:
            frames.append(env.render())
    error = float(np.linalg.norm(env.cube_pos[:2] - place))
    success = error < 0.015 and env.cube_pos[2] < 0.02
    env.close()
    return success, error, frames


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trials", type=int, default=3, help="pick-and-place attempts to record")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--video", default="videos/pick_place.mp4")
    args = p.parse_args(argv)

    all_frames, results = [], []
    for t in range(args.trials):
        ok, err, frames = run_pick_place(seed=args.seed + t, render=bool(args.video))
        results.append(ok)
        all_frames += frames
        print(f"trial {t}: {'placed' if ok else 'FAILED'} (error {err * 100:.1f} cm)")
    print(f"success {np.mean(results):.0%}")
    if args.video:
        Path(args.video).parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(args.video, all_frames, fps=25)
        print(f"video: {args.video}")


if __name__ == "__main__":
    main()
