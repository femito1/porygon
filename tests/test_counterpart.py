"""The search's one extra option (scripts/netv2_counter): the favourite move's other version, with or without Terastallizing. The rule, and what the live player does with it."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from scripts.netv2_ledger import deepplayer as D  # noqa: E402
from scripts.netv2_ledger.deep import counterpart  # noqa: E402


@pytest.mark.parametrize("moves, extra", [
    ({6: .7, 7: .295, 22: .004, 23: .001}, [(22, .01)]),  # the favourite's own Tera version only
    ({6: .1, 23: .895, 7: .005}, [(7, .01)]),  # and the other way round
    ({6: .7, 7: .28, 22: .02}, []),  # above the cut already: it is in the menu anyway
    ({6: .7, 7: .3}, []),  # Tera is spent
    ({0: .6, 6: .396, 22: .004}, []),  # the favourite is a switch
    ({6: .99, 22: .01}, []),  # exactly the cut: in the menu
])
def test_the_rule(moves, extra):
    assert counterpart(np.array(list(moves)), np.array(list(moves.values())), .01) == extra


def player(monkeypatch, moves, value, counter, sampled=None, move=True):
    """What decide_at plays, and the menu it searched. value: action -> win probability in the simulated games."""
    s = D.DeepSearcher.__new__(D.DeepSearcher)
    s.net = s.device = None
    s.weights, s.finish, s.worlds, s.chunk, s.seconds, s.replace, s.tau, s.min_prob, s.temperature, s.seed, s.n, s.counter = np.array([1.0]), False, 4, 4, 9, False, .01, .01, .5, 0, 1, counter
    s.foe, s.why, s.raw, menus = {}, D.Counter(), {}, []
    s.stats = {"decisions": 0, "searched": 0, "changed": 0, "fallbacks": 0, "worlds": 0, "cut_short": 0}

    class Host:
        def call(self, op, batch):
            return [{"obs": None, "move": move, "faint": not move, "turn": 3}] if op == "ext" else [{"choice": batch[0]["action"]}]
    s.host = Host()
    legal, p = np.array(list(moves)), np.array(list(moves.values()))
    monkeypatch.setattr(D, "evaluate", lambda *a: [(legal, p / p.sum(), .5)])
    monkeypatch.setattr(D, "playouts", lambda net, host, jobs, worlds, **k: menus.extend([m for _, m, _, _ in jobs.values()]) or {r: {x: np.full((worlds, 1), value[x]) for x, _ in m} for r, (_, m, _, _) in jobs.items()})
    if sampled is not None:
        monkeypatch.setattr(D, "rng", lambda *a: type("R", (), {"choice": lambda self, legal, p: sampled})())
    return s.decide_at("r1", [], 0, "x", D.time.monotonic() + 9), menus, s.stats


TWO = {6: .7, 7: .294, 22: .003, 23: .003}
ONE = {6: .985, 7: .005, 22: .005, 23: .005}


def test_added_and_played_only_if_better(monkeypatch):
    got, menus, stats = player(monkeypatch, TWO, {6: .5, 7: .4, 22: .6}, True)
    assert got == 22 and menus == [[(6, .7), (7, .294), (22, .01)]] and stats["counterparts played"] == 1
    got, _, stats = player(monkeypatch, TWO, {6: .5, 7: .4, 22: .54}, True)  # 0.01 x log(0.01) = -0.046 against 0.01 x log(0.7) = -0.004: 4 points better is not enough
    assert got == 6 and stats["counterparts played"] == 0


def test_one_move_above_the_cut(monkeypatch):
    assert player(monkeypatch, ONE, {6: .5, 22: .6}, True)[0] == 22
    got, menus, stats = player(monkeypatch, ONE, {6: .5, 22: .5}, True, sampled=7)
    assert got == 7 and len(menus) == 1 and stats["changed"] == 0  # the choice without a search stands, also when it is not the favourite


def test_off_is_as_before(monkeypatch):
    got, menus, stats = player(monkeypatch, TWO, {6: .5, 7: .4}, False)
    assert got == 6 and menus == [[(6, .7), (7, .294)]] and "counterparts" not in stats
    got, menus, stats = player(monkeypatch, ONE, {}, False, sampled=6)
    assert got == 6 and menus == [] and stats["searched"] == 0
    assert player(monkeypatch, ONE, {}, True, sampled=6, move=False)[1] == []  # a replacement for a fainted one has no counterpart


def match(monkeypatch, tmp_path, moves, value, counter, sampled):
    """One pair of the match program (deep.py main) with a one-move battle: the records of its searched decisions."""
    import json
    from scripts.netv2_ledger import deep as M

    class Host:
        def __init__(self, *_):
            pass

        def call(self, op, batch):
            if op == "new":
                return [{"id": x["id"], "joint": True, "turn": 1, "decisions": [{"side": d, "obs": d} for d in (0, 1)]} for x in batch]
            played.extend((x["id"], c["side"], c["action"]) for x in batch for c in x.get("choices", ()))
            return [{"id": x["id"], "terminal": True, "winner": "p1", "turn": 2} for x in batch] if op == "step" else []

    class Process:
        stdin = type("S", (), {"close": lambda self: None})()
        __enter__, __exit__ = lambda self: self, lambda self, *_: None
    played, legal, p = [], np.array(list(moves)), np.array(list(moves.values()))
    monkeypatch.setattr(M, "load", lambda *a: type("N", (), {"eval": lambda self: self})())
    monkeypatch.setattr(M, "PackedHost", Host)
    monkeypatch.setattr(M.subprocess, "Popen", lambda *a, **k: Process())
    monkeypatch.setattr(M, "evaluate_by", lambda nets, which, host, obs, *a: [(legal, p / p.sum(), .5)] * len(obs))
    monkeypatch.setattr(M, "playouts", lambda net, host, jobs, worlds, **k: {r: {x: np.full((worlds, 1), value[x]) for x, _ in m} for r, (_, m, _, _) in jobs.items()})
    monkeypatch.setattr(M, "rng", lambda *a: type("R", (), {"choice": lambda self, legal, p: sampled})())
    net, out = tmp_path / "net.pt", tmp_path / f"{len(list(tmp_path.iterdir()))}.jsonl"
    net.write_bytes(b"x")
    monkeypatch.setattr(sys, "argv", ["deep", "--net", str(net), "--seed", "1", "--pairs", "1", "--worlds", "4", "--depth", "1", "--mean", "--out", str(out), *(["--counter"] if counter else [])])
    M.main()
    r = [json.loads(x) for x in out.read_text().splitlines()]
    assert r[-1]["kind"] == "end" and r[-1]["errors"] == 0 and len(played) == 4
    ours = [a for i, d, a in played if int(i.split(":")[1]) == d]
    return [x for x in r if x["kind"] == "root"], ours


def test_the_match_program_does_the_same(monkeypatch, tmp_path):
    roots, ours = match(monkeypatch, tmp_path, ONE, {6: .5, 22: .5}, True, 7)  # the sampled move 7 was not searched and stands (this crashed; found by Codex)
    assert ours == [7, 7] and [(x["old"], x["best"], x["worlds"], list(x["q"])) for x in roots] == [(7, 7, 4, ["6", "22"])] * 2
    roots, ours = match(monkeypatch, tmp_path, ONE, {6: .5, 22: .6}, True, 7)
    assert ours == [22, 22] and [x["best"] for x in roots] == [22, 22]
    roots, ours = match(monkeypatch, tmp_path, TWO, {6: .5, 7: .4, 22: .54}, True, 7)
    assert ours == [6, 6] and [x["prior"]["22"] for x in roots] == [.01, .01]
    roots, ours = match(monkeypatch, tmp_path, ONE, {}, False, 7)  # off: no search, as before
    assert ours == [7, 7] and roots == []


def test_the_shards():
    """Every seed once for each arm, the same for both, and the look is the first part of the whole."""
    from scripts.netv2_ledger import deep_tasks as T
    seeds = {(a, k): T.task(f"counter-{a}-{k}")[1] for a in ("P3", "CP3", "G", "CG") for k in range(400)}
    assert all(seeds["P3", k] == seeds["CP3", k] and seeds["G", k] == seeds["CG", k] for k in range(400))
    assert len({seeds[a, k] for a in ("P3", "G") for k in range(400)}) == 800 and all(8296000 <= x < 8296900 for x in seeds.values())
    a, b = T.task("counter-P3-0")[3], T.task("counter-CP3-0")[3]
    assert b[-1] == "--counter" and [x for x in b[:-1] if x != "unknown"] == [x for x in a if x != "64"]


def rule(p3, g, stage, n=4000):
    """The decision when the paired differences are these many +1/2, and the rest in pairs of +-1/4 that cancel."""
    from scripts.netv2_counter.score import decide
    d = {}
    for f, won in (("P3", p3), ("G", g)):
        d[f] = [.5 if won > 0 else -.5] * abs(won) + [.25, -.25] * ((n - abs(won)) // 2)
        d[f] += [0] * (n - len(d[f]))
    return decide(d, stage).split(" ")[0]


@pytest.mark.parametrize("p3, g, stage, n, answer", [
    (0, 0, 1, 1600, "CLOSED"), (1, 0, 1, 1600, "CONTINUE"), (1, -1, 1, 1600, "CLOSED"), (-40, 41, 1, 1600, "CONTINUE"),  # the look: only above zero goes on, however uneven
    (80, 80, 2, 4000, "ADVANCE"), (0, 0, 2, 4000, "CLOSED"), (-80, -80, 2, 4000, "CLOSED"),
    (160, -40, 2, 4000, "ADVANCE"), (160, -42, 2, 4000, "UNDECIDED"),  # one opponent at exactly -0.5, and just below
])
def test_the_decision(p3, g, stage, n, answer):
    assert rule(p3, g, stage, n) == answer


def test_undecided():
    from scripts.netv2_counter.score import decide, estimate
    d = {f: [1.0] * 1000 + [-1.0] * 970 + [0] * 2030 for f in ("P3", "G")}
    m, se = estimate(d)
    assert m - 1.645 * se < 0 < 1 < m + 1.96 * se and decide(d, 2) == "UNDECIDED"
