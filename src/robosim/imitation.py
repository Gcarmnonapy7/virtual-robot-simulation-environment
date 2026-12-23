"""Learn pick-and-place by imitating the scripted expert, with DAgger.

  robosim-imitate --out runs/pick_place_dagger
  robosim-eval runs/pick_place_dagger

Plain imitation only sees states the expert visits, so small mistakes snowball. DAgger fixes that:
the learner drives, the expert labels every state it reaches, and the learner trains on all of it.
The result is saved as a normal SAC model, so robosim-eval and robosim-view work on it.
Only the actor is trained; the critics are untrained, so it isn't a starting point for more RL.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC

import robosim  # noqa: F401
from robosim.config import AlgoConfig, Config, EnvConfig
from robosim.envs.manipulator import PickPlaceEnv
from robosim.expert import expert_action

NET_ARCH = [256, 256, 256]
EVAL_SEED = 900_000  # model selection; robosim-eval uses 1000+, training uses 100_000+


def collect(env, model, episodes, expert_share, rng, seed, noise=0.0):
    """Roll out a mix of expert and learner. Every state is labelled with the expert's action."""
    obs_all, act_all = [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        success_steps, done = 0, False
        expert_drives = rng.random() < expert_share
        while not done and success_steps < 25:  # a little of the final pose is enough
            label = expert_action(env)
            obs_all.append(obs)
            act_all.append(label)
            action = label if expert_drives or model is None else model.predict(obs, deterministic=True)[0]
            if noise:
                action = action + rng.normal(0, noise, len(action))
            obs, _, _, done, info = env.step(action)
            success_steps += info["is_success"]
    return np.array(obs_all, np.float32), np.array(act_all, np.float32)


def fit(model, obs, act, steps, lr, batch=512):
    """Regress the actor's deterministic action onto the expert's."""
    actor = model.actor
    obs, act = torch.as_tensor(obs), torch.as_tensor(act)
    opt = torch.optim.Adam(actor.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr * 0.05)
    actor.train()
    total = 0.0
    for _ in range(steps):
        idx = torch.randint(len(obs), (batch,))
        loss = torch.nn.functional.smooth_l1_loss(actor(obs[idx], deterministic=True), act[idx], beta=0.1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        total += loss.item()
    actor.eval()
    return total / steps


def success_rate(env, model, episodes, seed):
    wins = 0
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        while not done:
            obs, _, _, done, info = env.step(model.predict(obs, deterministic=True)[0])
        wins += info["is_success"]
    return wins / episodes


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=f"runs/pick_place_dagger_{time.strftime('%Y%m%d-%H%M%S')}")
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument("--episodes", type=int, default=100, help="episodes collected per round")
    p.add_argument("--fit-steps", type=int, default=3000, help="gradient steps per round")
    p.add_argument("--eval-episodes", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    env = PickPlaceEnv()
    policy_kwargs = {"net_arch": NET_ARCH}
    model = SAC("MlpPolicy", env, policy_kwargs=policy_kwargs, seed=args.seed, device="cpu", buffer_size=1)
    Config(name="pick_place_dagger", env=EnvConfig(id="robosim/PickPlace-v0"),
           algo=AlgoConfig(name="SAC", kwargs={"policy_kwargs": policy_kwargs})).save(out / "config.yaml")

    seed = 100_000 * (args.seed + 1)
    obs, act = collect(env, None, 2 * args.episodes, 1.0, rng, seed, noise=0.2)
    best = -1.0
    for r in range(args.rounds):
        last = r == args.rounds - 1
        loss = fit(model, obs, act, args.fit_steps * (3 if last else 1), lr=1e-3)
        rate = success_rate(env, model, args.eval_episodes, EVAL_SEED)
        print(f"round {r}: {len(obs)} examples | loss {loss:.4f} | success {rate:.0%}", flush=True)
        if rate >= best:
            best = rate
            model.save(out / "best_model")
        if not last:
            seed += 10_000
            new_obs, new_act = collect(env, model, args.episodes, 0.1, rng, seed, noise=0.05)
            obs, act = np.concatenate([obs, new_obs]), np.concatenate([act, new_act])
    model.save(out / "final_model")
    print(f"best {best:.0%}, saved to {out}")


if __name__ == "__main__":
    main()
