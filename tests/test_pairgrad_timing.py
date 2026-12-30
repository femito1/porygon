"""The training with paired advantages (scripts/netv2_pairgrad/timing): branches come from the training's own simulator processes and show what the battle would have shown; without them it is the ordinary training."""
import shutil
import sys
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
v2 = pytest.importorskip("porygon.v2.train")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import porygon.fastenv as fastenv  # noqa: E402
from porygon.fastenv import FastEnv  # noqa: E402
from porygon.fastenv_v2 import FastWorkers  # noqa: E402
from porygon.v2.spec import fields  # noqa: E402
from porygon.v2.workers import ACT, DONE, NEXT_V, REW, VAL, Packer  # noqa: E402
from scripts.netv2_pairgrad import screen  # noqa: E402
from scripts.netv2_pairgrad.timing import pairs, run  # noqa: E402

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
SEEN = [k for k in fields(9)]


def policy(seed):
    """a made-up network: its value is a number made of everything it sees, so two rows with the same value are the same row"""
    rng = np.random.default_rng(seed)

    def act(batch):
        mask = batch["action_mask"] > 0
        w = rng.random(mask.shape) ** 2 * mask + 1e-9 * mask
        probs = w / w.sum(1, keepdims=True)
        acts = np.array([rng.choice(mask.shape[1], p=p) for p in probs])
        value = np.array([zlib.crc32(b"".join(np.ascontiguousarray(batch[k][i]).tobytes() for k in SEEN)) / 2 ** 31 - 1 for i in range(len(acts))]) * 0.9
        return acts, np.log(probs[np.arange(len(acts)), acts]), value, probs
    return act


def collect(cls, js, tmp_path, monkeypatch, on, rollouts=2, size=250, check=False, workers=2):
    monkeypatch.setattr(fastenv, "JS", js)
    (tmp_path / "frozen").mkdir(exist_ok=True)
    for n in ("00000000001.pt", "00000000002.pt", "frozen/a.pt"):
        (tmp_path / n).touch()
    env = FastEnv("gen9randombattle", workers, 6, seed=3, encoder="v2", shaping=(0, 0, 0), own_tera=True, dyn_bots="heuristic,max_power")
    foe = policy(5)
    held = FastWorkers(env, 3)
    try:
        col = cls(env, Packer(9), policy(1), lambda name, b: foe(b)[0], seed=0, pool_per_worker=3, pool_dir=tmp_path, on_policy=True, p_baseline=0.2, p_frozen=0.3)
        col.on, col.check = on, check
        out = []
        for _ in range(rollouts):
            while col.n_closed < size:
                col.step()
            col.drain()
            out.append(col.take())
        return out
    finally:
        held.close()


@needs_node
def test_without_branches_it_is_the_ordinary_collector(tmp_path, monkeypatch):
    a = collect(pairs.Base, fastenv.JS, tmp_path, monkeypatch, False, workers=1)
    b = collect(pairs.PairCollector, Path(pairs.__file__).parent, tmp_path, monkeypatch, False, workers=1)
    for (s, e), (s2, e2) in zip(a, b):
        assert e == e2 and s.keys() == s2.keys()
        for k in s:
            assert len(s[k]) == len(s2[k]) and all(x[:6] == y[:6] and x[7:] == y[7:] for x, y in zip(s[k], s2[k]))


class Watched(pairs.PairCollector):
    """also notes the branches in which the opponent alone had to choose (a replacement, drawn anew) before the learner's next decision"""
    alone = set()

    def _branch_rows(self, w, b, rows):
        local = [int(s) for s in b.slot[rows] - w * self.env.span]
        for s in local:
            x = self.branches[w, s // 2 - self.half]
            if s % 2 != x["side"] and s ^ 1 not in local and not x["v"]:
                self.alone.add(id(x))
        super()._branch_rows(w, b, rows)


@needs_node
def test_a_branch_that_repeats_the_move_shows_the_battle_itself(tmp_path, monkeypatch):
    same = ends = 0
    Watched.alone.clear()
    for segs, _ in collect(Watched, Path(pairs.__file__).parent, tmp_path, monkeypatch, True, rollouts=6, check=True):
        for seg in segs.values():
            for t in seg:
                if len(t) > 10 and not t[10]["void"] and id(t[10]) not in Watched.alone:
                    x = t[10]
                    assert x["v"][0] == (None if t[DONE] else pytest.approx(t[NEXT_V], abs=0)) and x["r"][0] == t[REW]
                    same, ends = same + 1, ends + bool(t[DONE])
    assert same > 60 and ends > 0


@needs_node
def test_branches_and_their_coefficients(tmp_path, monkeypatch):
    foes, used = set(), 0
    for segs, _ in collect(pairs.PairCollector, Path(pairs.__file__).parent, tmp_path, monkeypatch, True):
        data = pairs.build_rollout(segs, Packer(9), screen.GAMMA, screen.U / screen.GAMMA)
        plain = pairs.base_build(segs, Packer(9), screen.GAMMA, screen.U / screen.GAMMA)
        assert all(np.array_equal(data[k], plain[k]) for k in plain)
        mean, sd, i = data["adv"].mean(), data["adv"].std() + 1e-8, 0
        for seg in segs.values():
            for j, t in enumerate(seg):
                x = t[10] if len(t) > 10 else None
                if x is None or x["void"]:
                    assert data["pair_c"][i] == 0 and data["pair_real"][i] == pytest.approx((data["adv"][i] - mean) / sd, abs=1e-5)
                else:
                    assert 1 <= len(x["v"]) == len(x["r"]) <= 2 and (len(x["v"]) == 2 or x["v"][0] is None) and x["b"] != -1
                    steps = [(t[REW], None if t[DONE] else t[NEXT_V])] + ([(seg[j + 1][REW], None if seg[j + 1][DONE] else seg[j + 1][NEXT_V])] if j + 1 < len(seg) and not t[DONE] else [])
                    real = screen.two_steps(t[VAL], steps)
                    other = screen.two_steps(t[VAL], list(zip(x["r"], x["v"]))[:2 if j + 1 < len(seg) or t[DONE] else 1])
                    c, r = screen.coefficients(float(data["adv"][i]), real, other, x["favourite"], x["p"])
                    assert data["pair_c"][i] == pytest.approx(c / sd, abs=1e-4) and data["pair_real"][i] == pytest.approx((r - mean) / sd, abs=1e-4)
                    assert x["favourite"] == (x["b"] != t[ACT])
                    foes.add(x["foe"]); used += 1
                i += 1
    assert used > 100 and None in foes and any(f and f.startswith("frozen/") for f in foes) and any(f and not f.startswith("frozen/") for f in foes)


def test_the_loss_without_pairs_is_the_ordinary_one():
    g = torch.Generator().manual_seed(0)
    n, k = 64, 14
    logits, mask = torch.randn(n, k, generator=g, requires_grad=True), torch.ones(n, k)
    act = torch.randint(k, (n,), generator=g)
    old = torch.log_softmax(logits.detach() + 0.1 * torch.randn(n, k, generator=g), -1)
    adv = torch.randn(n, generator=g)
    mb = {"action_mask": mask, "action": act, "logp": old.gather(1, act[:, None]).squeeze(1), "adv": adv, "ret": torch.zeros(n)}
    out = {"logits": logits, "win_logit": torch.zeros(n)}
    args = SimpleNamespace(adv_clip=0.0, clip_range=0.1, decoupled_rho=1.0)
    plain = pairs.base_losses(out, mb, args, True)["pg"]
    b = torch.randint(k, (n,), generator=g)
    more = {"pair_b": b, "pair_logp": old.gather(1, b[:, None]).squeeze(1), "pair_real": adv}
    assert torch.allclose(pairs.ppo_losses(out, mb | more | {"pair_c": torch.zeros(n)}, args, True)["pg"], plain)
    first = {**mb, "logp": torch.log_softmax(logits.detach(), -1).gather(1, act[:, None]).squeeze(1)}
    more["pair_logp"] = torch.log_softmax(logits.detach(), -1).gather(1, b[:, None]).squeeze(1)
    c = torch.randn(n, generator=g)
    got = torch.autograd.grad(pairs.ppo_losses(out, first | more | {"pair_c": c}, args, True)["pg"], logits)[0]
    want = torch.autograd.grad(-(adv * torch.log_softmax(logits, -1).gather(1, act[:, None]).squeeze(1) + c * torch.log_softmax(logits, -1).gather(1, b[:, None]).squeeze(1)).mean(), logits)[0]
    assert torch.allclose(got, want, atol=1e-7)


def test_the_order_of_the_updates_and_the_verdict(tmp_path):
    t = run.ABBA("all", tmp_path / "time.json", None, None)
    seen = []
    for i in range(run.WARM + 4 * run.GROUPS):
        assert t.now() == "all"
        seen.append(pairs.PairCollector.on)
        t.add(41000, 100.0 + 60 * seen[-1] + i, {"perf/col_pair_branches": 15000.0 * seen[-1]})
    pairs.PairCollector.on = False
    assert seen[run.WARM:] == [False, True, True, False] * run.GROUPS and seen[:run.WARM] == [False, True] * (run.WARM // 2)
    groups = run.groups(tmp_path / "time.json")
    assert groups.shape == (run.GROUPS, 2) and groups[:, 1].sum() / groups[:, 0].sum() == pytest.approx((160 + 19.5) / (100 + 19.5), rel=1e-3)
    d = np.stack([np.full(64, 1.64), np.ones(64)], 1)
    assert run.verdict(d, groups)[0].startswith("CLOSED") and run.verdict(d, np.ones((8, 2)))[0].startswith("ADVANCE")
