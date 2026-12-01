"""K4 decision tests. No checkpoint and no environment at import time."""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from k4_decide import (  # noqa: E402
    BOOT_REPS, COH_LEVEL, COH_LIFT, MSE_DROP, N_ROLLOUTS, SEED, TEST_BATTLES_MIN,
    TRAIN_BATTLES_MIN, TRAIN_ROWS, SeatLedger, audit_split, coherence, gae, game_id,
    is_test_game, match_rms, official_config, percentile_type7, relative_mse,
    rollout_reference, verdict,
)


def test_reward_lands_on_the_previous_decision():
    led = SeatLedger()
    # First decision's own reward is dropped. The next row's reward belongs to it.
    assert led.row(0, 0.25, True, False) == 0
    assert led.reward[0] == 0.0
    assert led.row(0, 0.5, True, False) == 1
    assert led.reward == [0.5, 0.0]
    assert led.row(0, -1.0, False, True) is None
    assert led.reward == [0.5, -1.0]
    assert led.done == [0.0, 1.0]
    assert led.closed == [[0, 1]]
    # The other seat does not receive this seat's reward.
    assert led.row(1, 1.0, True, False) == 2
    assert led.reward[2] == 0.0
    assert led.row(1, -1.0, False, True) is None
    assert led.closed[1] == [2]
    assert led.reward[2] == -1.0


def test_gae_bootstraps_the_next_value_until_the_terminal():
    # Two decisions. The second is terminal, so its bootstrap is zero.
    reward = np.array([0.0, 1.0])
    value = np.array([0.2, 0.4])
    done = np.array([0.0, 1.0])
    adv = gae(reward, value, done, gamma=0.5, lam=0.5)
    delta1 = 1.0 - 0.4
    delta0 = 0.0 + 0.5 * 0.4 - 0.2
    expect1 = delta1
    expect0 = delta0 + 0.5 * 0.5 * expect1
    assert np.allclose(adv, [expect0, expect1])
    try:
        gae(reward, value, np.array([0.0, 0.0]))
    except ValueError:
        pass
    else:
        raise AssertionError("an open segment must be rejected")


def test_rms_match_is_causal():
    pub = np.array([3.0, 0.0, 4.0])
    priv = np.array([1.0, 0.0, 1.0])
    out = match_rms(pub, priv)
    assert abs(out[0] - 3.0) < 1e-9
    # Step 1 still sees only the first two advantages. The future 4 does not move it.
    assert abs(out[1]) < 1e-9
    changed = match_rms(np.array([3.0, 0.0, 100.0]), priv)
    assert abs(changed[0] - out[0]) < 1e-9
    assert abs(changed[1] - out[1]) < 1e-9
    assert abs(changed[2] - out[2]) > 1e-6


def test_split_and_reference_rules():
    gid = game_id(SEED, 0, 0)
    assert gid.endswith(":0:0")
    assert is_test_game(gid) in (True, False)
    train = [game_id(SEED, 0, k) for k in range(1, 6) if not is_test_game(game_id(SEED, 0, k))]
    test = [game_id(SEED, 0, k) for k in range(1, 6) if is_test_game(game_id(SEED, 0, k))]
    assert audit_split(train, test) is None
    assert audit_split(train + test[:1], test) is not None
    full = np.array([[1.0, 0.0], [3.0, 0.0], [5.0, 0.0]])
    ref = rollout_reference(full, 1)
    assert np.allclose(ref, [3.0, 0.0])
    batches = np.array([[3.0, 0.0], [5.0, 0.0]])
    assert abs(relative_mse(batches, ref) - np.median([0.0, (4.0 / 9.0)])) < 1e-9


def test_coherence_of_a_shared_direction():
    g = np.ones((6, 4))
    ids = np.array([0, 0, 1, 1, 2, 2])
    assert abs(coherence(g, ids) - 1.0) < 1e-9
    noise = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]], dtype=np.float64)
    # Cross-rollout products are negative, so the unbiased estimate is negative. That is the dg-06 ratio.
    assert abs(coherence(noise, np.array([0, 0, 1, 1])) - (-0.5)) < 1e-9


def _passing(**over):
    rng = np.random.default_rng(0)
    ids = np.repeat(np.arange(N_ROLLOUTS), 4)
    pub = rng.normal(size=(len(ids), 8))
    priv = np.ones((len(ids), 8)) + rng.normal(scale=1e-3, size=(len(ids), 8))
    sample = {
        "n_train": TRAIN_ROWS,
        "n_train_battles": TRAIN_BATTLES_MIN,
        "n_test_battles": TEST_BATTLES_MIN,
        "n_games": 10000,
        "n_errors": 0,
        "n_empty": 0,
        "n_rollouts": N_ROLLOUTS,
        "leakage_ok": True,
        "mse_pub": np.full(N_ROLLOUTS, 1.0),
        "mse_priv": np.full(N_ROLLOUTS, 0.5),
        "grads_pub": pub,
        "grads_priv": priv,
        "rollout_ids": ids,
    }
    sample.update(over)
    return sample


def test_verdict_gates():
    go = verdict(_passing())
    assert go["decision"] == "GO", go
    assert go["mse_reduction"] >= MSE_DROP
    assert go["coh_priv"] >= COH_LEVEL
    assert go["coh_lift"] >= COH_LIFT
    assert go["mse_lo"] > 0 and go["coh_lo"] > 0
    kill = verdict(_passing(mse_priv=np.full(N_ROLLOUTS, 1.0), grads_priv=_passing()["grads_pub"]))
    assert kill["decision"] == "KILL", kill
    failed = verdict(_passing(leakage_ok=False))
    assert failed["decision"] == "FAILED"
    short = verdict(_passing(n_train=10))
    assert short["decision"] == "FAILED"
    assert official_config({
        "seed": SEED, "train_rows": TRAIN_ROWS, "epochs": 3, "batch": 4096,
        "workers": 4, "battles": 1, "lr": 7e-5, "rollouts": 8, "rollout_n": 40960,
    }) is None
    assert official_config({"seed": 1}) is not None
    xs = np.arange(11, dtype=np.float64)
    assert abs(percentile_type7(xs, 0.5) - np.percentile(xs, 50)) < 1e-12


def test_projection_matches_the_k2_transform():
    import importlib.util
    from k4_decide import SRHT
    k2 = Path(os.environ["K4_K2"]) / "project.py" if os.environ.get("K4_K2") else HERE.parent / "netv2_k2" / "project.py"
    if not k2.is_file():
        raise AssertionError(f"k2 project.py not found at {k2}")
    spec = importlib.util.spec_from_file_location("k2project", k2)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    g = np.linspace(-1.0, 1.0, 1000)
    assert np.allclose(SRHT(1000, 64, SEED).apply(g), mod.SRHT(1000, 64, SEED).apply(g))


def test_runner_names_the_official_path_uses():
    src = (HERE / "k4_run.py").read_text()
    assert "collect_rollout_marked" not in src
    assert "def check_teams" not in src
    tree = ast.parse(src)
    imported = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "k4_decide":
            imported.update(a.name for a in node.names)
    for name in ("gae", "TEST_BATTLES_MIN", "TRAIN_BATTLES_MIN", "SeatLedger", "verdict"):
        assert name in imported, name
    # The official call must mention the held-out battle minimum by name, not only the train one.
    official = src.split("def run_measurement", 1)[1].split("def main", 1)[0]
    assert "TEST_BATTLES_MIN if official else 1" in official
    assert "tanh(" in src


def test_detached_advantage_does_not_enter_the_privileged_module():
    import torch
    from torch import nn

    class Actor(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(4, 3)

        def forward(self, x):
            return self.lin(x)

    class Priv(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(5, 4)

        def forward(self, z):
            return self.emb(z).mean(dim=(1, 2))

    torch.manual_seed(0)
    actor, priv = Actor(), Priv()
    x = torch.randn(8, 4)
    z = torch.randint(0, 5, (8, 2))
    adv = priv(z).detach()
    loss = -(adv * torch.log_softmax(actor(x), -1)[:, 0]).mean()
    loss.backward()
    assert actor.lin.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in priv.parameters())
    actor.zero_grad()
    priv.zero_grad()
    leaked = -(priv(z) * torch.log_softmax(actor(x), -1)[:, 0]).mean()
    leaked.backward()
    assert priv.emb.weight.grad.abs().sum() > 0


def test_heads_and_team_ids():
    import torch
    from k4_heads import PrivHead, fresh_heads

    sizes = {"species": 4, "item": 4, "ability": 4, "move": 4, "tera": 19}
    torch.manual_seed(0)
    a, b = fresh_heads(8, 16, sizes, SEED)
    torch.manual_seed(0)
    c, d = fresh_heads(8, 16, sizes, SEED)
    assert torch.equal(a.net[0].weight, c.net[0].weight)
    assert torch.equal(b.emb["move"].weight, d.emb["move"].weight)
    field = torch.zeros(2, 8)
    mons = torch.zeros(2, 12, 8)
    z = torch.zeros(2, 6, 8, dtype=torch.long)
    assert a(field, mons).shape == (2,)
    assert b(field, mons, z).shape == (2,)
    assert isinstance(b, PrivHead)
    js = os.environ.get("K4_JS", "")
    if not js:
        return
    proc = subprocess.Popen(
        ["node", str(HERE / "k4_teams.js")],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, env={**os.environ, "K4_JS": js},
    )
    assert proc.stdin and proc.stdout
    proc.stdin.write("".join(f"{SEED * 1000} {k}\n" for k in range(6)))
    proc.stdin.close()
    lines = [ln for ln in proc.stdout.read().splitlines() if ln.strip()]
    err = proc.stderr.read() if proc.stderr else ""
    code = proc.wait(timeout=60)
    assert code == 0, err[-400:]
    teams = [json.loads(ln) for ln in lines[:6]]
    assert len({json.dumps(t) for t in teams}) == 6
    oneshot = subprocess.run(
        ["node", str(HERE / "k4_teams.js")],
        input=f"{SEED * 1000} 5\n",
        check=False, capture_output=True, text=True, env={**os.environ, "K4_JS": js},
        timeout=60,
    )
    assert oneshot.returncode == 0, oneshot.stderr[-400:]
    assert json.loads(oneshot.stdout) == teams[5]
    for side in teams[0]:
        assert len(side) == 6 and all(len(mon) == 8 for mon in side)


if __name__ == "__main__":
    test_reward_lands_on_the_previous_decision()
    test_gae_bootstraps_the_next_value_until_the_terminal()
    test_rms_match_is_causal()
    test_split_and_reference_rules()
    test_coherence_of_a_shared_direction()
    test_verdict_gates()
    test_projection_matches_the_k2_transform()
    test_runner_names_the_official_path_uses()
    test_detached_advantage_does_not_enter_the_privileged_module()
    test_heads_and_team_ids()
    print("ok")
