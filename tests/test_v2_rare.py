"""RARE pairs (--rare, porygon.v2.rare): the loader (rows dropped for the right reasons, split by game), the loss (gradient -delta on the gap at the start,
minimum at u = kappa x delta), and `ppo_update` (bit-identical at coef 0, moves the gap toward kappa x delta when on). CPU, tiny net, files in tmp_path."""

import base64
import copy
import json
import shutil

import numpy as np
import pytest
import torch

from porygon.v2.rare import PairSet, rare_loss
from porygon.v2.spec import fields
from porygon.v2.train import parse_args, ppo_update
from tests.test_v2_distill import CPU, GEN, np_state, rollout, same, tiny_net

A, B = 6, 22  # a move and a tera action: different tokens even on zero observations
LEGAL = [0, 1, 6, 22]


@pytest.fixture
def tmp(tmp_path):
    yield tmp_path
    shutil.rmtree(tmp_path, ignore_errors=True)


def write_pairs(path, games, delta=0.5, seed=7, bad=()):
    """delta: the label, written as results ra = [1, 2 delta] and rb = [1 - ..., ...] whose mean difference is delta; the stored "delta" field is wrong on purpose."""
    dt = np.dtype([(k, np.dtype(d), tuple(s)) for k, (s, d) in fields(GEN).items()])
    with open(path, "w") as f:
        f.write(json.dumps({"kind": "config", "seed": str(seed), "pairs": "2", "row": [[n, str(dt[n].base), list(dt[n].shape)] for n in dt.names]}) + "\n")
        for g in games:
            row = np.zeros(1, dt)
            row["action_mask"][0, LEGAL] = 1
            r = {"kind": "root", "id": str(g), "obs": base64.b64encode(row.tobytes()).decode(), "a": A, "b": B, "delta": -9.0, "ra": [1.0, 0.5 + delta], "rb": [1.0 - delta, 0.5],
                 "d0": 0.0, "ends": {str(A): [2, 0], str(B): [2, 0]}}
            if g in bad:
                r["ends"][str(A)] = [2, 1]  # a world refused the forced first choice
            f.write(json.dumps(r) + "\n")
        f.write(json.dumps({"kind": "void", "id": "x", "why": "a = b"}) + "\n")


def test_loader_drops_and_splits(tmp):
    write_pairs(tmp / "p0.jsonl", range(60), bad={3, 4})
    write_pairs(tmp / "p1.jsonl", range(2), seed=7)  # same seed and ids: duplicates
    ps = PairSet(str(tmp / "p*.jsonl"), GEN, 0.3, np.random.default_rng(0))
    assert ps.dropped == {"refused or unfinished": 2, "duplicate game": 2}
    assert len(ps.train_idx) + len(ps.val_idx) == 58 and len(ps.val_idx) > 0
    s = ps.sample(5)
    assert s["rare_a"].tolist() == [A] * 5 and s["action_mask"].shape[0] == 5 and (s["action_mask"][:, LEGAL] == 1).all()


def test_loss_gradient_and_minimum():
    logits = torch.zeros(3, 30, requires_grad=True)
    batch = {"rare_a": torch.tensor([A] * 3), "rare_b": torch.tensor([B] * 3), "rare_d0": torch.zeros(3), "rare_delta": torch.tensor([0.5, -0.25, 0.0])}
    loss, u = rare_loss(logits, batch, kappa=2.0)
    loss.backward()
    assert torch.allclose(logits.grad[:, A], -batch["rare_delta"] / 3) and torch.allclose(logits.grad[:, B], batch["rare_delta"] / 3)
    at = torch.zeros(3, 30)
    at[:, A] = 2.0 * batch["rare_delta"]  # u = kappa x delta: the minimum, zero gradient
    at.requires_grad_(True)
    rare_loss(at, batch, kappa=2.0)[0].backward()
    assert torch.allclose(at.grad, torch.zeros_like(at.grad), atol=1e-7)


def test_coef_zero_is_bit_identical_and_on_learns(tmp):
    write_pairs(tmp / "p0.jsonl", range(80), delta=0.5)
    ps = PairSet(str(tmp / "p0.jsonl"), GEN, 0.2, np.random.default_rng(0))
    data, ref = rollout(), tiny_net()
    runs = {}
    for name, extra, kw in (("default", [], {}), ("monitor", [], {"rare": ps})):
        args = parse_args(["--batch-size", "32", "--n-epochs", "2", *extra])
        net = copy.deepcopy(ref)
        opt = torch.optim.AdamW(net.param_groups(0.01), lr=1e-3)
        torch.manual_seed(0)
        np.random.seed(0)
        st = ppo_update(net, opt, data, args, CPU, False, True, **kw)
        runs[name] = (net, st, torch.get_rng_state(), np_state())
    (n0, s0, t0, r0), (n1, s1, t1, r1) = runs["default"], runs["monitor"]
    assert all(torch.equal(p, q) for p, q in zip(n0.parameters(), n1.parameters()))
    assert torch.equal(t0, t1) and np.array_equal(r0[0], r1[0])
    assert all(same(s0[k], s1[k]) for k in s0 if not k.startswith("perf/"))
    assert "loss/rare" not in s1 and np.isfinite(s1["diag/rare_val_loss"]) and s1["diag/rare_val_u"] == pytest.approx(0.0, abs=1e-5)

    args = parse_args(["--batch-size", "32", "--n-epochs", "4", "--rare-coef", "1.0", "--rare-batch", "64", "--rare-kappa", "2.0"])
    net = copy.deepcopy(ref)
    opt = torch.optim.AdamW(net.param_groups(0.01), lr=1e-2)
    zero_adv = rollout(adv=False)
    torch.manual_seed(0)
    sts = [ppo_update(net, opt, zero_adv, args, CPU, False, True, rare=ps) for _ in range(6)]
    assert sts[0]["diag/rare_val_u"] == pytest.approx(0.0, abs=1e-5)
    assert sts[-1]["diag/rare_val_u"] > 0.3 and sts[-1]["diag/rare_val_agree"] == 1.0  # toward kappa x delta = 1.0
    assert sts[-1]["diag/rare_val_pa"] > sts[0]["diag/rare_val_pa"]
    assert np.isfinite(sts[0]["diag/rare_gnorm"]) and sts[0]["diag/rare_gnorm"] > 0
