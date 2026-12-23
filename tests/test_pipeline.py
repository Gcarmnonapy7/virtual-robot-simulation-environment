"""End-to-end smoke test: tiny training run, then evaluation and video."""
from pathlib import Path

from robosim.config import Config
from robosim.evaluate import main as eval_main
from robosim.train import train


def test_train_then_evaluate(tmp_path: Path):
    cfg = Config.load(Path(__file__).parents[1] / "configs" / "reacher_sac.yaml")
    cfg.train.total_timesteps = 400
    cfg.train.eval_freq = 200
    cfg.train.eval_episodes = 1
    cfg.train.checkpoint_freq = 200
    cfg.algo.kwargs["learning_starts"] = 100
    cfg.train.output_dir = str(tmp_path)

    run = train(cfg)
    assert (run / "final_model.zip").exists()
    assert (run / "best_model.zip").exists()
    assert any((run / "checkpoints").iterdir())

    eval_main([str(run), "--episodes", "1"])
    assert (run / "rollout.mp4").stat().st_size > 0
