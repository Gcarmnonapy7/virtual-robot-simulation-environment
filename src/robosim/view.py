"""Watch a policy live in the interactive MuJoCo viewer (needs a display: run on your own machine).

  MUJOCO_GL=glfw robosim-view runs/<run>
  MUJOCO_GL=glfw robosim-view --random
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ["MUJOCO_GL"] = os.environ.get("MUJOCO_GL", "glfw")

import gymnasium as gym  # noqa: E402
import mujoco.viewer  # noqa: E402

import robosim  # noqa: E402,F401
from robosim.config import Config  # noqa: E402
from robosim.train import ALGOS  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", nargs="?")
    p.add_argument("--random", action="store_true")
    args = p.parse_args(argv)

    cfg = Config.load(Path(args.run_dir) / "config.yaml") if args.run_dir else Config()
    env = gym.make(cfg.env.id, **cfg.env.kwargs).unwrapped
    policy = None
    if args.run_dir and not args.random:
        run = Path(args.run_dir)
        path = run / "best_model.zip" if (run / "best_model.zip").exists() else run / "final_model.zip"
        policy = ALGOS[cfg.algo.name.upper()].load(path, device="cpu")

    obs, _ = env.reset()
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        while viewer.is_running():
            start = time.time()
            action = env.action_space.sample() if policy is None else policy.predict(obs, deterministic=True)[0]
            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                obs, _ = env.reset()
            viewer.sync()
            time.sleep(max(0.0, env.dt - (time.time() - start)))


if __name__ == "__main__":
    main()
