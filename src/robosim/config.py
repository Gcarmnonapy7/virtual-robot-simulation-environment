"""Experiment configuration: YAML file -> dataclasses."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml


@dataclass
class EnvConfig:
    id: str = "robosim/Reacher-v0"
    kwargs: dict = field(default_factory=dict)
    n_envs: int = 1


@dataclass
class AlgoConfig:
    name: str = "SAC"  # SAC | PPO | TD3
    policy: str = "MlpPolicy"
    kwargs: dict = field(default_factory=dict)


@dataclass
class TrainConfig:
    total_timesteps: int = 100_000
    seed: int = 0
    eval_freq: int = 5_000
    eval_episodes: int = 10
    checkpoint_freq: int = 20_000
    output_dir: str = "runs"


@dataclass
class Config:
    name: str = "experiment"
    env: EnvConfig = field(default_factory=EnvConfig)
    algo: AlgoConfig = field(default_factory=AlgoConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        raw = yaml.safe_load(Path(path).read_text()) or {}
        return cls(
            name=raw.get("name", Path(path).stem),
            env=EnvConfig(**raw.get("env", {})),
            algo=AlgoConfig(**raw.get("algo", {})),
            train=TrainConfig(**raw.get("train", {})),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(yaml.safe_dump(asdict(self), sort_keys=False))
