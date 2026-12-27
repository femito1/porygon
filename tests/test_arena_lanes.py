"""scripts/pkmnbot/lanes.py from both sides, with a made-up search: worker processes that die, freeze or get stuck, and aborts that come early, late or for the wrong call."""
import signal
import subprocess
import sys
import threading
import time

import pytest
from scripts.pkmnbot import lanes as L

WORKER = r'''
import sys, threading, time
from types import SimpleNamespace
class Fake:  # the interface of arena.Search
    deep = net = owner = None
    def __init__(self):
        self.stats, self.searcher, self.stop = {"decisions": 0}, SimpleNamespace(why={}), threading.Event()
    def decide(self, stream, focal, username, owner, seconds):
        s = float(stream[0])
        if s < 0: time.sleep(1000)
        time.sleep(.1)  # an abort that comes now finds no search yet
        self.stop.clear(); self.owner = owner
        try:
            if self.stop.wait(s): raise RuntimeError("ended by abort")
        finally: self.owner = None
        self.stats["decisions"] += 1
        return "move 1"
    def abort(self, owner):
        if self.owner == owner: self.stop.set()
    def kill(self): pass
sys.modules["scripts.pkmnbot.arena"] = SimpleNamespace(searches_of=lambda arms, seed: {"a": Fake()})
from scripts.pkmnbot import lanes
lanes.warm = lambda s: None
lanes.work({"arms": {}, "seed": 0})
'''


@pytest.fixture
def make(monkeypatch):
    monkeypatch.setattr(L.Lane, "start", lambda self: self.attach(subprocess.Popen([sys.executable, "-c", WORKER], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)))
    monkeypatch.setattr(L, "OVER_S", .5)
    monkeypatch.setattr(L, "DROP_S", .5)
    pools = []

    def make(count):
        pools.append(L.Lanes(count, {}, 0, lambda text: None))
        return pools[-1], L.Arm(pools[-1], "a", None, False)
    yield make
    for p in pools:
        p.close()


def go(arm, searches_for, owner, seconds=3.0, more=""):
    start = time.monotonic()
    try:
        r = arm.decide([str(searches_for), more], 0, "x", owner, seconds)
    except RuntimeError as e:
        r = repr(e)
    return r, time.monotonic() - start


def together(arm, **jobs):
    out = {}
    threads = [threading.Thread(target=lambda k=k, a=a: out.update({k: go(arm, a[0], k, *a[1:])})) for k, a in jobs.items()]
    for t in threads:
        t.start()
    time.sleep(.2)
    return out, threads


def back(pool, count):
    end = time.monotonic() + 5
    while pool.free.qsize() < count and time.monotonic() < end:
        time.sleep(.05)
    return pool.free.qsize() == count and not pool.tickets


def test_a_worker_that_died_idle_is_replaced(make):
    pool, arm = make(2)
    assert go(arm, .1, 1)[0] == "move 1"
    pool.lanes[0].proc.kill()
    pool.lanes[0].proc.wait()
    assert [go(arm, .1, k)[0] for k in (2, 3, 4)] == ["move 1"] * 3
    assert back(pool, 2) and arm.stats["decisions"] == 4


def test_abort_ends_only_its_own_search(make):
    pool, arm = make(2)
    out, threads = together(arm, b=(2, 3), c=(2, 3))
    late, waiting = together(arm, d=(.1, 10))  # no worker is free
    pool.abort("d")
    pool.abort("b")
    for t in threads + waiting:
        t.join()
    assert "abort" in out["b"][0] and out["b"][1] < 1.5 and out["c"][0] == "move 1" and "nobody waits" in late["d"][0]
    assert back(pool, 2)


def test_abort_before_the_search_has_begun_and_after_its_end(make):
    pool, arm = make(1)
    done = threading.Event()
    threading.Thread(target=lambda: (time.sleep(.03), pool.abort("a"), done.set()), daemon=True).start()
    r, took = go(arm, 2, "a")
    assert "abort" in r and took < 1 and done.is_set()
    lane = pool.lanes[0]
    out, threads = together(arm, b=(.6, 3))
    lane.drop(lane.n - 1)  # what a late abort of the call before does
    pool.abort("a")
    threads[0].join()
    assert out["b"][0] == "move 1" and back(pool, 1)


def test_the_same_question_again_after_a_reconnect(make):
    pool, arm = make(2)
    first = {}
    old = threading.Thread(target=lambda: first.update(r=go(arm, 2, "x")))
    old.start()
    time.sleep(.2)
    pool.abort()  # the connection has closed
    out, threads = together(arm, x=(2, 3))  # the replay has the same owner; meanwhile the old call ends
    old.join()
    assert "abort" in first["r"][0] and len(pool.tickets) == 1
    pool.abort("x")
    threads[0].join()
    assert "abort" in out["x"][0] and out["x"][1] < 1.5 and back(pool, 2)


def test_a_frozen_worker_holds_up_nobody(make):
    pool, arm = make(2)
    for lane in pool.lanes:
        lane.proc.send_signal(signal.SIGSTOP)
    out, threads = together(arm, a=(.1, 3, "x" * 300000), b=(.1, 3, "x" * 300000))  # more than a pipe holds
    start = time.monotonic()
    pool.abort("a")
    assert time.monotonic() - start < .05
    for t in threads:
        t.join()
    assert "stuck" in out["a"][0] and out["a"][1] < 1.5 and "stuck" in out["b"][0] and out["b"][1] < 4
    assert back(pool, 2) and go(arm, .1, "c")[0] == "move 1"


def test_stuck_and_busy(make):
    pool, arm = make(2)
    r, took = go(arm, -1, "stuck", 1)
    assert "stuck" in r and took < 2.5 and back(pool, 2)
    out, threads = together(arm, e=(1.5, 3), f=(1.5, 3))
    assert "busy" in go(arm, .1, "g", 2)[0]
    for t in threads:
        t.join()
    assert out["e"][0] == out["f"][0] == "move 1"


def test_no_worker_is_started_again_after_the_end(make):
    pool, arm = make(2)
    out, threads = together(arm, a=(2, 3))
    procs = [lane.proc for lane in pool.lanes]
    pool.close()
    for t in threads:
        t.join()
    time.sleep(.5)
    assert "ended" in out["a"][0] and [lane.proc for lane in pool.lanes] == procs and all(p.poll() is not None for p in procs)


def test_the_gate():
    from copy import deepcopy

    from scripts.pkmnbot.lanes_gate import BAD, gate
    arm = {"answers": 1200, "searched": 700, "fallbacks": 0, "cut_short": 0, "crashes": 0, "cut_%": 0.0, "p95": 3.0, "p99": 4.0, "max": 6.0}
    one = {"complete": True, "at_once": 1, "drops": 0, "bad": dict.fromkeys(BAD, 0), "arms": {"live": dict(arm), "sight": dict(arm)}}
    many = {**deepcopy(one), "at_once": 5}
    assert gate(one, many, 5) == []

    def wrong(change):
        m = deepcopy(many)
        change(m)
        return gate(one, m, 5)
    for change in (lambda m: m["bad"].update(no_rqid=1), lambda m: m["bad"].update(after_end=1), lambda m: m.update(at_once=1), lambda m: m.update(bad={}), lambda m: m["arms"].pop("sight"),
                   lambda m: m["arms"]["live"].update({"cut_%": .504}), lambda m: m["arms"]["live"].update(max=31.0), lambda m: m["arms"]["sight"].update(p95=4.5), lambda m: m["arms"]["live"].update(answers=999)):
        assert wrong(change)
