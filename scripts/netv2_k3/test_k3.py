"""K3 rules. No engine and no checkpoint."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from k3_decide import (
    RANK_ATTEMPTS, REL_BAR, SCORE_TIE, TRAIN_ROWS, Splitter, audit_split, brier_ci,
    closing_line, game_id, is_test_game, keep_row, official_config, paired_battle_briers,
    percentile_type7, probabilities, rank_label, sigmoid, verdict,
)
from k3_run import BinStore, _finalize, _ranking_sample, feature_dtype


def test_game_ids_follow_the_host_order():
    span = 64
    sp = Splitter(8281401, span)
    # two seats of battle 0, then the host's end-and-restart order, then battle 1
    first = sp.on_decision(0)
    assert sp.on_decision(1) == first
    assert sp.on_done(0) == first
    assert sp.on_done(1) == first
    second = sp.on_decision(0)
    assert sp.on_decision(1) == second
    assert second != first
    other = sp.on_decision(2)  # battle position 1, side 0
    assert other != first and other != second
    assert game_id(8281401, 1, 0, 0).startswith(f"{8281401 * 1000 + 1}:")
    worker = Splitter(8281401, span)
    assert worker.on_decision(64) == game_id(8281401, 1, 0, 0)
    assert worker.on_decision(65) == game_id(8281401, 1, 0, 0)


def test_split_is_a_pure_function_of_the_id():
    gid = game_id(8281401, 0, 3, 4)
    assert is_test_game(gid) == is_test_game(gid)
    seen = {is_test_game(game_id(1, 0, 0, i)) for i in range(50)}
    assert seen == {False, True}
    leak = audit_split([gid], [gid])
    assert leak == "battle in both splits"
    train = [game_id(3, 0, 0, i) for i in range(30) if not is_test_game(game_id(3, 0, 0, i))]
    test = [game_id(3, 0, 0, i) for i in range(30) if is_test_game(game_id(3, 0, 0, i))]
    assert audit_split(train, test) is None
    assert audit_split(test, train) is not None


def test_keep_row_drops_fainted_and_our_empty_slots():
    present = [1] * 12
    fainted = [0] * 12
    assert keep_row(present, fainted) == [True] * 12
    present[1] = 0
    assert keep_row(present, fainted)[1] is False
    present[1] = 1
    fainted[4] = 1
    assert keep_row(present, fainted)[4] is False
    # an unseen opponent stays, including one whose fainted flag is set while present is 0
    present[9] = 0
    fainted[9] = 1
    assert keep_row(present, fainted)[9] is True
    try:
        keep_row([1] * 11, [0] * 11)
    except ValueError:
        pass
    else:
        raise AssertionError("short row")


def test_sigmoid_and_brier_groups():
    assert sigmoid(0.0) == 0.5
    assert sigmoid(80.0) > 1.0 - 1e-12
    assert sigmoid(-80.0) < 1e-12
    probs = probabilities([0.0, 80.0, -80.0, 1.0])
    assert np.allclose(probs, [sigmoid(z) for z in (0.0, 80.0, -80.0, 1.0)])
    xs = np.linspace(-3, 3, 9)
    assert abs(percentile_type7(xs, 0.025) - float(np.percentile(xs, 2.5))) < 1e-12
    mb, ab = paired_battle_briers(
        [1, 1, 0],
        [1.0, 0.0, 0.5],
        [1.0, 1.0, 0.0],
        [1.0, 0.0, 0.5],
    )
    # battle 0, then battle 1. battle 0 is one row: (0.5-0.5)^2 = 0 and (0-0.5)^2 = 0.25
    assert abs(mb[0] - 0.0) < 1e-12 and abs(ab[0] - 0.25) < 1e-12
    # two decisions: mean errors 0 and 0, attention errors 0 and 1
    assert abs(mb[1] - 0.0) < 1e-12 and abs(ab[1] - 0.5) < 1e-12


def test_rank_label():
    assert rank_label(0.7, 0.4, 1, -1) is True
    assert rank_label(0.4, 0.7, 1, -1) is False
    assert rank_label(0.2, 0.9, 0, 0) is None
    assert rank_label(0.5, 0.5 + SCORE_TIE, 1, -1) is False
    assert rank_label(0.5, 0.5 + SCORE_TIE + 1e-5, -1, 1) is True


def _base_sample():
    return {
        "n_train": TRAIN_ROWS,
        "n_train_battles": 2000,
        "n_test_battles": 2000,
        "n_games": 4000,
        "n_errors": 0,
        "n_empty": 10,
        "n_rank_attempted": RANK_ATTEMPTS,
        "n_rank_scored": 400,
        "n_rank_harness_skips": 10,
        "battle_mean": [0.25] * 2000,
        "battle_attn": [0.20] * 2000,
        "decisive": [True] * 200,
    }


def test_verdict_gates():
    go = verdict(_base_sample())
    assert go["decision"] == "GO", go
    assert go["relative_lo"] > 0 and go["rank_lo"] > 0
    assert closing_line("GO").startswith("Stage 1")
    assert "not" in closing_line("KILL")
    again = verdict(_base_sample())
    assert again["relative_lo"] == go["relative_lo"]
    assert again["rank_lo"] == go["rank_lo"]

    under = _base_sample()
    under["battle_attn"] = [0.25] * 2000
    assert verdict(under)["decision"] == "KILL"

    coin = _base_sample()
    coin["decisive"] = [True, False] * 100
    assert verdict(coin)["decision"] == "KILL"

    short = _base_sample()
    short["n_train"] = TRAIN_ROWS - 1
    assert verdict(short)["decision"] == "FAILED"
    empty = _base_sample()
    empty["n_empty"] = 500
    empty["n_games"] = 500
    assert verdict(empty)["decision"] == "FAILED"
    assert official_config({
        "seed": 1, "train_rows": TRAIN_ROWS, "epochs": 3, "batch": 4096,
        "rank_attempts": RANK_ATTEMPTS, "workers": 4, "battles": 32,
        "lr": 7e-5, "temperature": 1.0,
    }) is not None


def test_ranking_statuses_cover_every_attempt():
    got = _ranking_sample([
        {"status": "scored", "label": True},
        {"status": "scored", "label": None},
        {"status": "no_branch"},
        {"status": "terminal"},
        {"status": "diverge"},
    ])
    assert got["n_rank_scored"] == 2 and got["decisive"] == [True]
    assert got["n_rank_harness_skips"] == 1
    try:
        _ranking_sample([{"status": "other"}])
    except RuntimeError:
        pass
    else:
        raise AssertionError("unknown status")


def test_store_and_finalize_roundtrip(tmp=pathlib.Path("/tmp/k3-store-test")):
    if tmp.exists():
        for child in tmp.iterdir():
            child.unlink()
    else:
        tmp.mkdir()
    d = 4
    train, test = BinStore(tmp / "train.bin", d), BinStore(tmp / "test.bin", d)
    row = (
        np.ones(d, np.float16),
        np.arange(12 * d, dtype=np.float16).reshape(12, d),
        np.full(d, 2, np.float16),
        np.full(d, 3, np.float16),
        np.array([1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0], np.uint8),
    )
    gid = next(game_id(9, 0, 0, i) for i in range(100) if not is_test_game(game_id(9, 0, 0, i)))
    bad = set()
    assert _finalize(gid, 1, [row], -1, [row], bad, train, test) == (1, 0, 0)
    assert train.n == 2 and test.n == 0 and train.ids == [gid]
    assert _finalize(gid, 0, [], 0, [], bad, train, test) == (0, 0, 1)
    bad.add(gid)
    assert _finalize(gid, 1, [row], -1, [row], bad, train, test) == (1, 1, 0)
    assert train.n == 2
    train.close()
    mm = train.open_memmap()
    assert mm["bid"][0] == mm["bid"][1] == 0
    assert abs(float(mm["y"][0]) - 1.0) < 1e-6
    assert abs(float(mm["y"][1]) - 0.0) < 1e-6
    assert mm["keep"][0][1] == 0 and mm["keep"][0][0] == 1
    assert feature_dtype(d).itemsize == train.dt.itemsize


def test_heads_and_one_train_step():
    try:
        import torch
        from torch import nn
    except ImportError:
        print("skip heads")
        return
    from k3_heads import AttnHead, MeanHead, MaskedAttnPool, fresh_heads
    from k3_run import predict_both, train_heads

    a, b = fresh_heads(8, 16, 8281401)
    c, d = fresh_heads(8, 16, 8281401)
    assert torch.equal(a.net[0].weight, c.net[0].weight)
    assert torch.equal(b.pool.q, d.pool.q)

    pool = MaskedAttnPool(4)
    with torch.no_grad():
        pool.q.copy_(torch.tensor([1.0, 0.0, 0.0, 0.0]))
    mons = torch.zeros(1, 12, 4)
    mons[0, 3] = torch.tensor([0.0, 1.0, 2.0, 3.0])
    keep = torch.zeros(1, 12, dtype=torch.bool)
    keep[0, 3] = True
    assert torch.allclose(pool(mons, keep), mons[0, 3].float())
    changed = mons.clone()
    changed[0, 0] = 50
    assert torch.allclose(pool(changed, keep), pool(mons, keep))
    assert torch.allclose(pool(changed, torch.zeros(1, 12, dtype=torch.bool)), torch.zeros(1, 4))

    field = torch.zeros(1, 4)
    mean = MeanHead(4, 8)
    attn = AttnHead(4, 8)
    spiked = torch.zeros(1, 12, 4)
    spiked[0, 0, 0] = 12
    quiet = torch.zeros(1, 12, 4)
    mask = torch.ones(1, 12, dtype=torch.bool)
    mask[0, 0] = False
    assert not torch.allclose(mean(field, spiked), mean(field, quiet))
    assert torch.allclose(
        attn(field, spiked, field, field, mask),
        attn(field, quiet, field, field, mask),
    )

    dt = feature_dtype(8)
    rows = np.zeros(64, dt)
    rng = np.random.default_rng(0)
    rows["field"] = rng.normal(size=(64, 8)).astype(np.float16)
    rows["mons"] = rng.normal(size=(64, 12, 8)).astype(np.float16)
    rows["own"] = rng.normal(size=(64, 8)).astype(np.float16)
    rows["opp"] = rng.normal(size=(64, 8)).astype(np.float16)
    rows["keep"] = 1
    rows["y"] = rng.random(64).astype(np.float16)
    rows["bid"] = np.arange(64) % 4
    mean8, attn8 = fresh_heads(8, 16, 5)
    before = mean8.net[0].weight.detach().clone()

    class Trunk(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1))

    trunk = Trunk()
    trunk.requires_grad_(False)
    train_heads(trunk, mean8, attn8, rows, 16, 1, 5, "cpu")
    assert not torch.equal(before, mean8.net[0].weight.detach())
    assert trunk.p.grad is None
    pm, pa = predict_both(mean8, attn8, rows, "cpu", 16)
    assert pm.shape == pa.shape == (64,) and np.isfinite(pm).all() and np.isfinite(pa).all()
    from k3_run import sample_actions
    logits = torch.full((1, 4), torch.finfo(torch.float32).min)
    mask = torch.tensor([[False, True, True, False]])
    saw_bad = False
    for seed in range(30):
        gen = torch.Generator().manual_seed(seed)
        acts, bad = sample_actions(logits, mask, gen, 1.0)
        if bool(bad[0]):
            saw_bad = True
            assert int(acts[0]) == 1
        else:
            assert int(acts[0]) in (1, 2)
    assert saw_bad


def test_runner_does_not_read_the_checkpoint_critic():
    src = pathlib.Path(__file__).with_name("k3_run.py").read_text()
    for banned in (".value_head", "win_logit", '["value"]', "lookahead2"):
        assert banned not in src, banned
    assert "binary_cross_entropy_with_logits" in src
    assert "keep_row(" in src
    import k3_run
    assert k3_run.TEST_BATTLES_MIN == 2000


if __name__ == "__main__":
    test_game_ids_follow_the_host_order()
    test_split_is_a_pure_function_of_the_id()
    test_keep_row_drops_fainted_and_our_empty_slots()
    test_sigmoid_and_brier_groups()
    test_rank_label()
    test_verdict_gates()
    test_ranking_statuses_cover_every_attempt()
    test_store_and_finalize_roundtrip()
    test_heads_and_one_train_step()
    test_runner_does_not_read_the_checkpoint_critic()
    # the bootstrap itself is deterministic across two calls; touch brier_ci once more on a tiny set
    lo, hi = brier_ci([0.2, 0.4], [0.1, 0.2], reps=20, seed=1)
    assert lo <= hi
    assert REL_BAR == 0.02
    print("ok")
