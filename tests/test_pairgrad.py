"""Counterfactual policy learning, stage 1 (scripts/netv2_pairgrad): the paired estimator means the same as the ordinary one, and the program does what it says on real battles."""
import itertools
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.netv2_pairgrad import score, screen  # noqa: E402


def tree(seed, depth=4, actions=3, luck=2):
    """a small made-up game: every state has a policy, a wrong value, and `luck` equally likely outcomes of each action, some of which end it"""
    g = np.random.default_rng(seed)

    def node(d):
        pi = g.dirichlet(np.ones(actions))
        kids = [[(float(g.choice([-1, 1])), None) if d == 1 or g.random() < .25 else (0.0, node(d - 1)) for _ in range(luck)] for _ in range(actions)]
        return {"pi": pi, "v": float(g.uniform(-1, 1)), "kids": kids}
    return node(depth)


def paths(s, first=None, most=99):
    """(probability, [action, ...], [value, ...], [reward, ...]) of every way the game can go on from s; the first action given; cut after `most` further decisions"""
    for a, p in enumerate(s["pi"]) if first is None else [(first, 1.0)]:
        for r, nxt in s["kids"][a]:
            q = p / len(s["kids"][a])
            if nxt is None:
                yield q, [a], [s["v"]], [r], None
            elif most == 1:
                yield q, [a], [s["v"]], [r], nxt["v"]
            else:
                for q2, acts, vs, rs, end in paths(nxt, most=most - 1):
                    yield q * q2, [a, *acts], [s["v"], *vs], [r, *rs], end


@pytest.mark.parametrize("seed", range(6))
def test_both_estimators_mean_the_same(seed):
    s = tree(seed)
    pi, grad = s["pi"], np.eye(3) - s["pi"]
    f = int(pi.argmax())
    p = pi[f]
    branch = {a: [(q, screen.two_steps(s["v"], list(zip(rs, [*vs[1:], end])))) for q, _, vs, rs, end in paths(s, a, 2)] for a in range(3)}
    assert all(abs(sum(q for q, _ in b) - 1) < 1e-12 for b in branch.values())
    plain, paired, total = np.zeros(3), np.zeros(3), 0
    for q, acts, vs, rs, _ in paths(s):
        whole, part = screen.advantages(vs, rs)
        a = acts[0]
        plain += q * whole[0] * grad[a]
        others = [(pi[b] / (1 - p), b) for b in range(3) if b != f] if a == f else [(1.0, f)]
        for w, o in others:
            for q2, d in branch[o]:
                cb, ca = screen.coefficients(whole[0], part[0], d, a == f, p)
                paired += q * w * q2 * (cb * grad[o if a == f else a] + ca * grad[a])
                total += q * w * q2
    assert abs(total - 1) < 1e-12 and np.allclose(plain, paired, atol=1e-12) and np.abs(plain).max() > 1e-3


def test_advantages_are_the_trainers():
    from porygon.v2.train import build_rollout
    from porygon.v2.workers import Packer
    from test_v2_train import empty_like_blob, transition
    g = np.random.default_rng(0)
    v, r = g.uniform(-1, 1, 7), np.array([0.0] * 6 + [1.0])
    packer = Packer(9)
    blob = empty_like_blob(packer)
    rows = [transition(blob, v[i], r[i], 0.0 if i == 6 else v[i + 1], i == 6) for i in range(7)]
    whole, part = screen.advantages(v, r)
    assert build_rollout({(0, 0): rows}, packer, screen.GAMMA, screen.LAM)["adv"] == pytest.approx(whole, abs=1e-6)
    d = r + screen.GAMMA * np.append(v[1:], 0) - v
    assert np.allclose(part[:-1], d[:-1] + screen.U * d[1:]) and part[-1] == pytest.approx(d[-1])


def test_rule():
    ok = dict(replays=50, replays_same=50, selected=1000, without=5)
    d = np.random.default_rng(0).gamma(5, 1, (64, 2))
    assert score.verdict(d * [2, 1], ok, .5)[0].startswith("GO ON") and score.verdict(d * [1.2, 1], ok, .5)[0].startswith("CLOSED")
    assert all(score.verdict(d * [2, 1], ok | x, p)[0].startswith("INVALID") for x, p in (({"replays_same": 49}, .5), ({"without": 11}, .5), ({}, .0005), ({"replays": 0, "replays_same": 0}, .5)))
    g = np.random.default_rng(1)
    noise = g.normal(size=(128, 500))
    assert score.same_mean(noise) > .001 and score.same_mean(noise + .3 * g.normal(size=500)) < .001
    with pytest.raises(SystemExit, match="NOT COMPLETE: 64 of 64"):
        score.main("/nonexistent")


@pytest.mark.skipif(not (ROOT / "pokemon-showdown/dist/sim").exists() or not shutil.which("node"), reason="no built Showdown")
def test_on_real_battles(tmp_path, monkeypatch):
    """Tiny random networks: every repeated turn is the battle's own, coefficients follow the formulas, the gradient is that of a plain loss, and the same seed gives the same numbers"""
    from porygon.v2.model import Net, load, save
    pool = tmp_path / "pool"
    (pool / "frozen").mkdir(parents=True)
    small = dict(d_model=16, n_layers=1, n_heads=2, ffn_mult=2, d_move=8, d_species=8, d_move_emb=8, d_item=4, d_ability=4, d_type=4, pair_hidden=4, value_hidden=16)
    for k, f in enumerate((tmp_path / "me.pt", pool / "001.pt", pool / "frozen/a.pt")):
        torch.manual_seed(k)
        n = Net(9, use_damage=True, **small)
        if k != 2:  # the fixed one is an older kind that does not see its own Tera types
            n.own_tera_visible = True
        save(n, f)
    monkeypatch.setattr(screen, "NEED", 70)
    monkeypatch.setattr(screen, "CUT", 0.1)
    real = screen.Nets.draw
    foes = itertools.cycle(["bot:heuristic", "001.pt", "frozen/a.pt", "self", "bot:max_power"])
    monkeypatch.setattr(screen.Nets, "draw", lambda self, g: (real(self, g), next(foes))[1])
    out = []
    for i in range(2):
        foes = itertools.cycle(["bot:heuristic", "001.pt", "frozen/a.pt", "self", "bot:max_power"])
        monkeypatch.setattr(sys, "argv", ["screen", "--net", str(tmp_path / "me.pt"), "--pool", str(pool), "--pair", "0", "--out", str(tmp_path / f"out{i}"), "--device", "cpu"])
        monkeypatch.setattr(screen, "block", (lambda f: lambda h, n, s, st: f(h, n, s, st, battles=3))(BLOCK))
        screen.main()
        out.append(np.load(tmp_path / f"out{i}/pair-000.npz"))
    x = out[0]
    s = json.loads(str(x["stats"]))
    assert s["replays"] >= 3 and s["replays_same"] == s["replays"] and s["decisions"] == 140 and s["selected"] > 40 and not s.get("errors") and not s["without"], s
    assert np.array_equal(x["dist"], out[1]["dist"]) and np.array_equal(x["whole"], out[1]["whole"])
    on = ~np.isnan(x["d_other"])
    assert np.allclose(x["c_other"][~on], 0) and np.allclose(x["c_real"][~on], x["whole"][~on]) and np.allclose(x["c_real"][on], (x["whole"] - x["d_real"])[on], atol=1e-5) and (x["S"][on] >= .1).all()
    assert {"bot:heuristic", "001.pt"} <= set(x["foes"].reshape(-1)) and x["sketch"].shape == (2, 2, screen.SKETCH)
    for m in (0, 1):  # the short projection keeps distances
        assert ((x["sketch"][0, m] - x["sketch"][1, m]) ** 2).sum() == pytest.approx(x["dist"][m], rel=.1)
    assert load(tmp_path / "me.pt").own_tera_visible


BLOCK = screen.block


def test_gap_gives_the_card_back(tmp_path):
    """The run in the idle time is gone, with the workers' own process groups, once the challenger's state or the end is there; it does not start if the state is there already."""
    import os, subprocess, time
    home = tmp_path / "pairgrad"
    for d in (home / "out", tmp_path / "main7085/challenger", tmp_path / "sighted/ckpt", tmp_path / "big"): d.mkdir(parents=True)
    (tmp_path / "sighted/ckpt/ckpt_007083128832.pt").touch()
    mark = str(37_000_000 + os.getpid())
    (home / "run.sh").write_text(f"for i in 1 2; do timeout 300 bash -c 'sleep {mark}; true' & done; touch $P_HOME/up; wait\n")
    env = os.environ | dict(P_RUNS=str(tmp_path), P_BIG=str(tmp_path / "big"), P_AGAIN="0.2")
    alive = lambda: subprocess.run(["pgrep", "-f", f"sleep {mark}"], capture_output=True, text=True).stdout.split()
    start = lambda seconds: subprocess.Popen(["bash", "scripts/netv2_pairgrad/gap.sh", str(int(time.time()) + seconds), "2"], env=env, stdout=subprocess.PIPE, text=True)

    def until(what, seconds=10):
        end = time.time() + seconds
        while not what() and time.time() < end: time.sleep(0.05)
        return what()
    p = start(60)
    assert until(lambda: len(alive()) >= 2) and p.poll() is None
    (tmp_path / "sighted/ckpt/ckpt_007085690880.pt").touch()
    assert "stopped: the challenger's state is there; 0 of 64 kept" in p.communicate(timeout=10)[0] and until(lambda: not alive())
    assert "not started" in start(60).communicate(timeout=10)[0] and not alive()
    (tmp_path / "sighted/ckpt/ckpt_007085690880.pt").unlink(); (home / "up").unlink()
    p = start(3)
    assert until((home / "up").exists) and "stopped: the end of the gap" in p.communicate(timeout=10)[0] and until(lambda: not alive())
