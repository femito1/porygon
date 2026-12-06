"""Focused parser, validation, checkpoint-compat, and fastenv transport tests for --dense-tera-targets."""

import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from porygon.v2.train import _validate_dense_tera_args, parse_args


def test_parser_default_off_and_flag_on():
    args_default = parse_args([])
    assert args_default.dense_tera_targets is False
    args_on = parse_args(["--dense-tera-targets"])
    assert args_on.dense_tera_targets is True


def test_validate_rejects_non_fastenv_and_non_gen9():
    with pytest.raises(SystemExit, match="--dense-tera-targets"):
        _validate_dense_tera_args(parse_args(["--dense-tera-targets", "--collector", "showdown"]), 9)
    with pytest.raises(SystemExit, match="--dense-tera-targets"):
        _validate_dense_tera_args(parse_args(["--dense-tera-targets", "--collector", "fastenv"]), 4)


def test_validate_resume_semantics():
    on_args = parse_args(["--dense-tera-targets", "--collector", "fastenv", "--resume", "ckpt.pt"])
    off_args = parse_args(["--collector", "fastenv", "--resume", "ckpt.pt"])

    # Refuses ckpt dense_tera_targets=True without flag
    with pytest.raises(SystemExit, match="--dense-tera-targets"):
        _validate_dense_tera_args(off_args, 9, {"args": {"dense_tera_targets": True}})

    # Allows resuming dense_tera_targets=True with flag
    _validate_dense_tera_args(on_args, 9, {"args": {"dense_tera_targets": True}})

    # Legacy checkpoints missing flag (or missing args) remain compatible
    _validate_dense_tera_args(off_args, 9, {})
    _validate_dense_tera_args(off_args, 9, {"args": {}})

    # Base False -> explicit True is allowed for a future fork
    _validate_dense_tera_args(on_args, 9, {"args": {"dense_tera_targets": False}})
    _validate_dense_tera_args(on_args, 9, {"args": {}})


def test_build_env_getattr_compat_and_transport(monkeypatch):
    import porygon.fastenv_v2 as fv2

    seen = {}

    class DummyEnv:
        def __init__(self, fmt, n, bpw, *, seed, encoder, shaping, dyn_bots, own_tera, dense_tera_targets):
            seen["fmt"] = fmt
            seen["encoder"] = encoder
            seen["own_tera"] = own_tera
            seen["dense_tera_targets"] = dense_tera_targets
            self.restart_dead = False

    monkeypatch.setattr(fv2, "FastEnv", DummyEnv)
    monkeypatch.setattr(fv2, "FastWorkers", lambda env, pool_per_worker: env)

    # Older args namespace missing dense_tera_targets defaults to False via getattr
    legacy_args = SimpleNamespace(
        format="gen9randombattle", fastenv_workers=1, fastenv_battles=4, fastenv_pool_share=0.0,
        n_battles=4, pool_battles=0, shaping=(0.05, 0.05, 0.0), p_baseline=0.0,
    )
    fv2.build_env(legacy_args, seed=1)
    assert seen["dense_tera_targets"] is False

    # Explicit dense_tera_targets=True is forwarded
    on_args = SimpleNamespace(**vars(legacy_args), dense_tera_targets=True)
    fv2.build_env(on_args, seed=1)
    assert seen["dense_tera_targets"] is True


def test_fastenv_rejects_non_gen9_or_non_v2():
    from porygon.fastenv import FastEnv

    with pytest.raises(ValueError, match="dense_tera_targets"):
        FastEnv("gen4randombattle", 1, 2, seed=1, encoder="v2", dense_tera_targets=True)
    with pytest.raises(ValueError, match="dense_tera_targets"):
        FastEnv("gen9randombattle", 1, 2, seed=1, encoder="v1", dense_tera_targets=True)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_fastenv_dense_tera_transport_and_obs_invariance():
    from porygon.fastenv import FastEnv

    batches = {}
    for dense in (False, True):
        env = FastEnv("gen9randombattle", 1, 4, seed=5, encoder="v2", shaping=(0, 0, 0), dense_tera_targets=dense)
        try:
            assert env.dense_tera_targets is dense
            batches[dense] = dict(env.poll_all())[0]
        finally:
            env.close()

    off, on = batches[False], batches[True]
    # Turn 1: no one has terastallized, so default aux_tera is all -1 while dense fills the revealed lead's tera type
    assert (off.cols["aux/aux_tera"] == -1).all()
    assert (on.cols["aux/aux_tera"][:, 0] >= 1).all()
    assert (on.cols["aux/aux_tera"][:, 1:] == -1).all()
    # Policy observations and action masks are byte-identical
    obs_keys = [k for k in off.cols if k.startswith("obs/")]
    assert set(obs_keys) == {k for k in on.cols if k.startswith("obs/")}
    for k in obs_keys:
        assert np.array_equal(off.cols[k], on.cols[k])
    assert np.array_equal(off.cols["mask"], on.cols["mask"])


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_host_js_rejects_invalid_dense_tera_targets():
    host_js = Path(__file__).resolve().parents[2] / "fastenv" / "js" / "host.js"
    for extra in (["--format", "gen4randombattle", "--encoder", "v2"],
                  ["--format", "gen9randombattle", "--encoder", "v1"]):
        res = subprocess.run(
            ["node", str(host_js), *extra, "--dense-tera-targets", "1"],
            capture_output=True, text=True, check=False,
        )
        assert res.returncode != 0
        assert "dense-tera-targets" in res.stderr
