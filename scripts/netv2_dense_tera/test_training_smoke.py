"""The smoke must not silently reset the learning recipe or lose its arm flag."""
from pathlib import Path

import pytest

from training_smoke import recipe_args


@pytest.mark.parametrize("dense", [False, True])
def test_recipe_round_trip_and_isolated_resume(tmp_path, dense):
    saved = dict(lr=7e-5, gae_lambda=.754, n_epochs=3, batch_size=4096,
                 micro_batch=2048, rollout=40960, p_frozen=.67, p_baseline=.08,
                 frozen=["/models/p3.pt"], kl_anchor="/models/p3.pt", anchor=None,
                 dense_tera_targets=not dense, run_dir="/live/main", pool_dir="/live/pool",
                 max_updates=None, max_hours=None, reset_optimizer=True)
    parent = tmp_path / "checkpoint.pt"
    root = tmp_path / "treatment" / "resumed"
    args = recipe_args(saved, parent, root, dense, 17)
    for key in ("lr", "gae_lambda", "n_epochs", "batch_size", "micro_batch", "rollout",
                "p_frozen", "p_baseline"):
        assert getattr(args, key) == saved[key]
    assert args.frozen == [Path("/models/p3.pt")]
    assert args.kl_anchor == Path("/models/p3.pt") and args.anchor is None
    assert args.resume == parent and args.run_dir == root
    assert args.pool_dir == root.parent / "pool"
    assert args.dense_tera_targets is dense and args.reset_optimizer is False
    assert args.max_updates == 1 and args.seed == 17
    assert saved["run_dir"] == "/live/main"
