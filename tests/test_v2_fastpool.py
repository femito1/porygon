"""--opp-fast (porygon.v2.fastpool, OppStack.bind(keep=True)): the opponents are the same nets with the same logits."""

import numpy as np
import pytest
import torch

from porygon.v2 import model as M
from porygon.v2 import stacked
from porygon.v2.fastpool import Loader, parts, split
from porygon.v2.stacked import OppStack
from porygon.v2.synthetic import synthetic_obs
from porygon.v2.train import opp_fast_now, opp_parts, parse_args

from test_v2_stacked_opp import PROD, SMALL, fake_trainer, legal_diff, make_net, per_net


def obs_of(n: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    return synthetic_obs(9, n, int(rng.integers(4, 9)), rng)


def same(a: M.Net, b: M.Net) -> None:
    sa, sb = a.state_dict(), b.state_dict()
    assert sa.keys() == sb.keys() and a.cfg == b.cfg and a.gen == b.gen and not b.training
    assert all(sa[k].dtype == sb[k].dtype and torch.equal(sa[k], sb[k]) for k in sa)
    assert {n: (x.shape, x.dtype) for n, x in a.named_buffers()} == {n: (x.shape, x.dtype) for n, x in b.named_buffers()}
    assert all(torch.equal(x, y) for x, y in zip(a.buffers(), b.buffers()))
    assert getattr(a, "own_tera_visible", False) == getattr(b, "own_tera_visible", False)
    assert [type(m) for m in a.modules()] == [type(m) for m in b.modules()]


def halve(path) -> None:  # what the compaction of old snapshots does: half precision parameters
    ck = torch.load(path, weights_only=False)
    names = {n for n, _ in M.net_from_checkpoint(ck).named_parameters()}
    ck["state_dict"] = {k: v.half() if k in names else v for k, v in ck["state_dict"].items()}
    torch.save(ck, path)


@pytest.mark.parametrize("cfg", [SMALL, PROD])
def test_loader_gives_the_same_net(tmp_path, cfg):
    files = []
    for s in range(6):
        net = make_net(s, **cfg)
        if s in (3, 4):
            net.own_tera_visible = True
        files.append(M.save(net, tmp_path / f"{s}.pt"))
    halve(files[2]), halve(files[4])
    lo = Loader("cpu")
    nets = [lo.load(f) for f in files]
    assert (lo.slow, lo.fast) == (2, 4)  # one ordinary load per kind: blind and sighted
    ob = obs_of(5, 3)
    for f, net in zip(files, nets):
        ref = M.load(f)
        same(ref, net)
        assert torch.equal(per_net(ref, ob), per_net(net, ob))
        assert torch.equal(per_net(ref, ob), per_net(net, ob))  # again, with the cached entity tables
    assert len({id(p) for net in nets for p in net.parameters()}) == sum(len(list(n.parameters())) for n in nets)


def test_loader_other_buffers_and_unusual_files(tmp_path):
    a, b = (M.save(make_net(s, **SMALL), tmp_path / f"{s}.pt") for s in (0, 1))
    ck = torch.load(b, weights_only=False)
    key = "ent_species.table"  # (the damage layer's own tables are not in the files)
    ck["state_dict"][key] = ck["state_dict"][key] + 1  # another version of the static tables
    torch.save(ck, tmp_path / "old.pt")
    ck2 = torch.load(b, weights_only=False)
    ck2["state_dict"]["damage.gone"] = torch.zeros(3)  # what an older damage layer may have left in a file
    torch.save(ck2, tmp_path / "older.pt")
    lo = Loader("cpu")
    for f in (a, "old.pt", b, "old.pt", "older.pt", "older.pt"):
        same(M.load(tmp_path / f), lo.load(tmp_path / f))
    assert (lo.slow, lo.fast) == (4, 2)
    torch.save({**ck, "state_dict": {k: v for k, v in ck["state_dict"].items() if k != "absent"}}, tmp_path / "bad.pt")
    with pytest.raises(RuntimeError):
        lo.load(tmp_path / "bad.pt")
    with pytest.raises(Exception):
        lo.load(tmp_path / "none.pt")


def test_kept_slots_same_logits_fewer_fills(monkeypatch):
    nets = [make_net(s, **SMALL) for s in range(24)]
    rng = np.random.default_rng(5)
    old, new = OppStack(nets[0]), OppStack(nets[0])
    fills = [0, 0]
    for step in range(60):
        live = nets[step // 5:step // 5 + 12]  # the active opponents change slowly
        now = [n for n in live if rng.random() < 0.6] or live[:1]
        obs = [obs_of(int(rng.integers(1, 4)), int(rng.integers(1 << 30))) for _ in now]
        (a, ra), (b, rb) = old.logits(now, obs), new.logits(now, obs, keep=True)
        fills = [fills[0] + ra, fills[1] + rb]
        for x, y, ob in zip(a, b, obs):
            assert legal_diff(x, y, ob) < 1e-5
        for st in (old, new):
            assert st.release({id(n) for n in live})
        assert new.capacity <= 24
    assert fills[1] == len({id(n) for n in nets[:23]}) < fills[0] / 4, fills  # each net copied in once
    two, _ = new.logits([nets[20], nets[20]], [obs[0], obs[0]], keep=True)  # one net under two names
    assert torch.equal(two[0], two[1])


def test_split_rule():
    assert split([16, 15, 14, 13] + [2] * 5 + [1] * 33) == 4
    assert split([5, 4, 3]) == 0 and split([]) == 0  # too few nets
    assert split([3] * 60) == 0  # no padding
    assert split([4] + [1] * 20) == 0  # saves 60 rows
    rng = np.random.default_rng(1)
    for _ in range(300):
        c = rng.integers(1, 30, rng.integers(4, 60)).tolist()
        at, d = split(c), sorted(c, reverse=True)
        if at:
            assert len(c) * d[0] - at * d[0] - (len(c) - at) * d[at] >= 100


def test_parts_and_option():
    assert parts("") == frozenset() and parts("all") == {"load", "slots", "split"} and parts("load,slots") == {"load", "slots"}
    with pytest.raises(AssertionError):
        parts("load,quick")
    assert opp_parts(parse_args(["--opp-fast", "load,slots"])) == {"load", "slots"} and opp_parts(parse_args([])) == frozenset()
    a = parse_args(["--opp-fast", "all", "--opp-fast-ab", "3"])
    assert [bool(opp_fast_now(a.opp_fast, a.opp_fast_ab, u)) for u in range(60)] == ([False] * 3 + [True] * 6 + [False] * 3) * 4 + [True] * 12
    assert opp_fast_now("load", 0, 7) == "load" and opp_fast_now("", 3, 4) == ""


@pytest.mark.parametrize("fast", ["load", "slots", "split", "all"])
def test_trainer_same_logits_order_and_records(tmp_path, monkeypatch, fast):
    """The trainer's stacked call with and without --opp-fast: same nets looked up, same loads and evictions, same
    logits per item in the same order, one item without a file."""
    seen = {}
    trainers = []
    for i, argv in enumerate(([], ["--opp-fast", fast])):
        t = fake_trainer(tmp_path / str(i), "--stacked-opp", "--snapshot-cache", "20", *argv)
        (t.pool_dir / "frozen").mkdir(parents=True, exist_ok=True)
        for s in range(26):
            net = make_net(s, **SMALL)
            if s % 5 == 0:
                net.own_tera_visible = True
            M.save(net, t.pool_dir / (f"frozen/f{s}.pt" if s < 3 else f"{s:03d}.pt"))
        out = seen[i] = []
        monkeypatch.setattr(t, "_opp_sample", lambda lg, batch, out=out: (out.append(lg), np.zeros(len(batch["action_mask"])))[1],
                            raising=False)
        trainers.append(t)
    rng = np.random.default_rng(2)
    names = [f"frozen/f{s}.pt" for s in range(3)] + [f"{s:03d}.pt" for s in range(3, 26)] + ["gone.pt"]
    pad = [0, 0]
    for step in range(12):
        pick = sorted(rng.choice(len(names), 14, replace=False).tolist())
        items = []
        for k, j in enumerate(pick):
            ob = obs_of(30 if k in (5, 6) else int(rng.integers(1, 3)), step * 100 + k)
            items.append((names[j], {**ob, "tera_v21": np.zeros_like(ob["tera"]), "tera_p_v21": ob["tera_p"]}))
        for i, t in enumerate(trainers):
            _, st = t._opp_act_many(items)
            assert "opp_stack_errors" not in st and st["opp_rows"] == sum(len(ob["action_mask"]) for _, ob in items)
            pad[i] += st["opp_rows_padded"]
        a, b = (list(t.snapshots) for t in trainers)
        assert a == b  # the same cache in the same order
        for x, y, (_, ob) in zip(seen[0][-14:], seen[1][-14:], items):
            assert (x is None) == (y is None)
            if x is not None:
                assert legal_diff(x, y, ob) < 1e-5
    assert trainers[0].pool_loads.take()[0] == trainers[1].pool_loads.take()[0]
    if fast in ("split", "all"):
        assert pad[1] < 0.6 * pad[0]


def test_switching_parts_keeps_the_logits(tmp_path, monkeypatch):
    """--opp-fast-ab: the same trainer goes from one way to the other and back."""
    ts = [fake_trainer(tmp_path / str(i), "--stacked-opp", "--snapshot-cache", "9", "--opp-fast", f) for i, f in enumerate(("", "all"))]
    seen = [[], []]
    for t, out in zip(ts, seen):
        for s in range(16):
            M.save(make_net(s, **SMALL), t.pool_dir / f"{s:03d}.pt")
        monkeypatch.setattr(t, "_opp_sample", lambda lg, b, out=out: (out.append(lg), np.zeros(len(b["action_mask"])))[1], raising=False)
    rng = np.random.default_rng(4)
    for step in range(24):
        ts[1].args.opp_fast = opp_fast_now("all", 3, step)
        items = [(f"{j:03d}.pt", obs_of(int(rng.integers(1, 4)), step * 50 + j)) for j in rng.choice(16, 7, replace=False)]
        for t in ts:
            assert "opp_stack_errors" not in t._opp_act_many(items)[1]
        for x, y, (_, ob) in zip(seen[0][-7:], seen[1][-7:], items):
            assert legal_diff(x, y, ob) < 1e-5
    assert ts[1].pool_fast.fast and list(ts[0].snapshots) == list(ts[1].snapshots)
