"""Evaluate a trained run (or a random baseline) and record a video.

  robosim-eval runs/<run>                     # uses best_model.zip, falls back to final_model.zip
  robosim-eval runs/<run> --model checkpoints/model_20000_steps.zip
  robosim-eval --env robosim/Reacher-v0 --random
"""
from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import imageio
import numpy as np

import robosim  # noqa: F401
from robosim.config import Config
from robosim.train import ALGOS


def evaluate(env, policy=None, episodes=20, record_episodes=3, seed=1000):
    returns, successes, frames = [], [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done, ep_return, info = False, 0.0, {}
        while not done:
            action = env.action_space.sample() if policy is None else policy.predict(obs, deterministic=True)[0]
            obs, reward, terminated, truncated, info = env.step(action)
            ep_return += reward
            done = terminated or truncated
            if ep < record_episodes:
                frames.append(env.render())
        returns.append(ep_return)
        successes.append(bool(info.get("is_success", False)))
    return {"mean_return": float(np.mean(returns)), "std_return": float(np.std(returns)),
            "success_rate": float(np.mean(successes))}, frames


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", nargs="?")
    p.add_argument("--model", help="model path, relative to run_dir or absolute")
    p.add_argument("--env", help="env id (needed with --random)")
    p.add_argument("--random", action="store_true")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--video", help="output .mp4 (default: <run_dir>/rollout.mp4)")
    args = p.parse_args(argv)

    cfg = Config.load(Path(args.run_dir) / "config.yaml") if args.run_dir else Config()
    env_id = args.env or cfg.env.id
    env = gym.make(env_id, render_mode="rgb_array", **cfg.env.kwargs)

    policy = None
    if not args.random:
        if not args.run_dir:
            p.error("give a run_dir, or --random")
        run = Path(args.run_dir)
        path = run / args.model if args.model else next(
            (run / f for f in ("best_model.zip", "final_model.zip") if (run / f).exists()), None)
        if path is None:
            p.error(f"no model found in {run}")
        policy = ALGOS[cfg.algo.name.upper()].load(path, device="cpu")
        print(f"model: {path}")

    stats, frames = evaluate(env, policy, episodes=args.episodes)
    print(f"success rate {stats['success_rate']:.0%} | return {stats['mean_return']:.1f} ± {stats['std_return']:.1f}")

    video = Path(args.video or (Path(args.run_dir) / "rollout.mp4" if args.run_dir else "random_rollout.mp4"))
    video.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(video, frames, fps=env.metadata["render_fps"])
    print(f"video: {video}")
    env.close()


if __name__ == "__main__":
    main()
