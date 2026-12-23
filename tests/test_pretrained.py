"""The published models must load and still do their job."""
from pathlib import Path

import pytest

from robosim.config import Config
from robosim.evaluate import evaluate
from robosim.train import ALGOS
from robosim.vision import main as vision

PRETRAINED = Path(__file__).parents[1] / "pretrained"


@pytest.mark.parametrize("name, least", [("reacher_sac", 0.8), ("manipulator_reach", 0.8), ("pick_place", 0.8)])
def test_pretrained_policy(name, least):
    import gymnasium as gym

    cfg = Config.load(PRETRAINED / name / "config.yaml")
    policy = ALGOS[cfg.algo.name].load(PRETRAINED / name / "best_model.zip", device="cpu")
    env = gym.make(cfg.env.id, **cfg.env.kwargs)
    stats, _ = evaluate(env, policy, episodes=20, record_episodes=0)
    assert stats["success_rate"] >= least


def test_pretrained_camera_pick_and_place():
    folder = str(PRETRAINED / "pick_place")
    assert vision(["eval", "--vision", f"{folder}/vision.pt", "--policy", folder, "--episodes", "8"]) >= 0.75
