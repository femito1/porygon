"""A search that is cut off compares the candidate moves over the turns that all of them have reached (Codex R66, claim 2)."""
import numpy as np
import pytest

pytest.importorskip("torch")
from scripts.netv2_ledger import deep

A, B = 0, 1
# what the critic says at each step of the fork; None: a fainted Pokemon is being replaced, no scored position
LINES = {A: [.60, .65, .65, .65], B: [.70, None, .20, .20]}


class Host:
    def __init__(self, lines, clock, round=1):
        self.lines, self.clock, self.at, self.round = lines, clock, {}, round

    def state(self, i):
        n = self.at[i]
        value = self.lines[int(i.rsplit(":", 1)[1])][n]
        turn = 2 + sum(x is not None for x in self.lines[int(i.rsplit(":", 1)[1])][:n])
        return {"id": i, "joint": value is not None, "turn": turn, "decisions": [{"side": 0, "obs": value or 0.0}]}

    def call(self, op, batch):
        if op == "world":
            return [{"id": w["id"], "sampled": True, "obs": None} for w in batch]
        if op == "fork":
            self.at = {f["id"]: 0 for f in batch}
        elif op == "step":
            self.clock[0] += self.round
            for s in batch:
                self.at[s["id"]] += 1
        else:
            return []
        return [self.state(f["id"]) for f in batch]


def search(monkeypatch, lines, deadline, round=1):
    clock = [0]
    monkeypatch.setattr(deep.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(deep, "evaluate_by", lambda nets, which, host, obs, device, temp: [([0], [1.0], v) for v in obs])
    why = deep.Counter()
    return deep.playouts(None, Host(lines, clock, round), {"r": (0, [(A, .5), (B, .5)], (1,), 1)}, worlds=4, depth=3, temp=1.0, device="cpu", seed=1, why=why,
                         deadline=deadline, early=True, least=0)["r"], why


def test_a_line_that_waits_for_a_replacement_does_not_keep_its_old_value(monkeypatch):
    q, why = search(monkeypatch, LINES, 1.5)  # cut off after A has two scored turns and B one
    assert why["cut short"] == 1
    assert np.allclose(q[A], .60) and np.allclose(q[B], .70)  # both as after one turn, and not .65 against .70


def test_a_search_that_ends_in_time_is_not_touched(monkeypatch):
    q, why = search(monkeypatch, LINES, 99)
    assert not why["cut short"]
    assert np.allclose(q[A], [.60, .65, .65]) and np.allclose(q[B], [.70, .20, .20])


def test_the_cut_waits_until_every_world_has_a_scored_turn(monkeypatch):
    q, why = search(monkeypatch, {A: [.6] * 4, B: [None, .2, .2, .2]}, .5)  # the time is over before B is scored at all (Codex R67)
    assert len(q[A]) == 4 and np.allclose(q[A], .6) and np.allclose(q[B], .2)
    assert why["cut short"] == 1 and not why["cut short: worlds without a scored turn"]


def test_a_world_that_never_gets_a_scored_turn_does_not_hold_the_cut_up(monkeypatch):
    q, why = search(monkeypatch, {A: [.6] * 9, B: [None] * 9}, .5)
    assert q is None or not len(q[A])
    assert why["cut short: worlds without a scored turn"] == 4


def test_the_wait_for_a_scored_turn_is_bounded_in_time_as_well(monkeypatch):
    """Codex R68: six slow rounds would take far longer than the ceiling."""
    late = {A: [.6] * 9, B: [None, None, None, .2, .2, .2, .2, .2, .2]}
    q, why = search(monkeypatch, late, .5)  # rounds of 1 s: the third one gives B its first scored turn
    assert np.allclose(q[B], .2) and not why["cut short: worlds without a scored turn"]
    q, why = search(monkeypatch, late, .5, round=6)  # rounds of 6 s: after the second one the ten seconds are over
    assert (q is None or not len(q[A])) and why["cut short: worlds without a scored turn"] == 4
