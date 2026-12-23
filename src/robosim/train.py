"""Train a policy from a YAML config.

  robosim-train configs/reacher_sac.yaml
  robosim-train configs/reacher_sac.yaml --timesteps 5000          # quick test
  robosim-train configs/reacher_sac.yaml --resume runs/<run>/checkpoints/model_20000_steps.zip

Each run writes to runs/<name>_<timestamp>/:
  config.yaml, final_model.zip, best_model.zip, checkpoints/, tb/ (TensorBoard), evaluations.npz
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor

import robosim  # noqa: F401  (registers environments)
from robosim.config import Config

ALGOS = {"SAC": SAC, "PPO": PPO, "TD3": TD3}


def train(cfg: Config, resume: str | None = None) -> Path:
    run_dir = Path(cfg.train.output_dir) / f"{cfg.name}_{time.strftime('%Y%m%d-%H%M%S')}"
    (run_dir / "checkpoints").mkdir(parents=True)
    cfg.save(run_dir / "config.yaml")

    env = make_vec_env(cfg.env.id, n_envs=cfg.env.n_envs, seed=cfg.train.seed, env_kwargs=cfg.env.kwargs)
    eval_env = Monitor(gym.make(cfg.env.id, **cfg.env.kwargs))

    Algo = ALGOS[cfg.algo.name.upper()]
    if resume:
        model = Algo.load(resume, env=env, device="cpu")
    else:
        model = Algo(
            cfg.algo.policy, env, seed=cfg.train.seed, device="cpu", verbose=1,
            tensorboard_log=str(run_dir / "tb"), **cfg.algo.kwargs,
        )

    n = cfg.env.n_envs  # callback frequencies count vectorized steps
    callbacks = [
        CheckpointCallback(max(cfg.train.checkpoint_freq // n, 1), str(run_dir / "checkpoints"), "model"),
        EvalCallback(
            eval_env, eval_freq=max(cfg.train.eval_freq // n, 1), n_eval_episodes=cfg.train.eval_episodes,
            best_model_save_path=str(run_dir), log_path=str(run_dir), deterministic=True,
        ),
    ]

    try:
        model.learn(cfg.train.total_timesteps, callback=callbacks, log_interval=10,
                    reset_num_timesteps=not resume)
    except KeyboardInterrupt:
        print("Interrupted: saving current model.")
    model.save(run_dir / "final_model")
    env.close()
    eval_env.close()
    print(f"Run saved to {run_dir}")
    return run_dir


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config")
    p.add_argument("--timesteps", type=int, help="override train.total_timesteps")
    p.add_argument("--seed", type=int)
    p.add_argument("--resume", help="checkpoint .zip to continue training from")
    args = p.parse_args(argv)

    cfg = Config.load(args.config)
    if args.timesteps:
        cfg.train.total_timesteps = args.timesteps
    if args.seed is not None:
        cfg.train.seed = args.seed
    train(cfg, resume=args.resume)


if __name__ == "__main__":
    main()
