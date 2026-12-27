"""scripts/pkmnbot/lanes.py, the arena client's side, against a stand-in worker: idle death, abort while waiting and while searching, a stuck worker, every worker busy."""
import subprocess
import sys
import threading
import time

import pytest
from scripts.pkmnbot import lanes as L

WORKER = r'''
import json, sys, threading, time
stop = threading.Event(); print(json.dumps({"ready": True}), flush=True)
def answer(q):
    s = float(q["stream"][0]); stop.clear()
    if s < 0: return
    a = {"error": "ended by abort"} if stop.wait(s) else {"choice": "move 1"}
    print(json.dumps({"id": q["id"], **a, "stats": {"decisions": 1}, "why": {}}), flush=True)
for line in sys.stdin:
    q = json.loads(line)
    stop.set() if "abort" in q else threading.Thread(target=answer, args=(q,), daemon=True).start()
'''


@pytest.fixture
def pool(monkeypatch):
    def start(self):
        self.proc = subprocess.Popen([sys.executable, "-c", WORKER], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.answers = L.queue.Queue()
        threading.Thread(target=self.read, args=(self.proc, self.answers), daemon=True).start()
    monkeypatch.setattr(L.Lane, "start", start)
    monkeypatch.setattr(L, "OVER_S", .5)
    p = L.Lanes(2, {}, 0, lambda text: None)
    yield p
    for lane in p.lanes:
        lane.proc.kill()


def go(arm, searches_for, owner, seconds=3.0):
    start = time.monotonic()
    try:
        r = arm.decide([str(searches_for)], 0, "x", owner, seconds)
    except RuntimeError as e:
        r = repr(e)
    return r, time.monotonic() - start


def together(arm, **jobs):
    out = {}
    threads = [threading.Thread(target=lambda k=k, a=a: out.update({k: go(arm, a[0], k, a[1])})) for k, a in jobs.items()]
    for t in threads:
        t.start()
    time.sleep(.2)
    return out, threads


def test_a_worker_that_died_idle_is_replaced(pool):
    arm = L.Arm(pool, "a", None, False)
    assert go(arm, .1, 1)[0] == "move 1"
    pool.lanes[0].proc.kill()
    pool.lanes[0].proc.wait()
    assert [go(arm, .1, k)[0] for k in (2, 3, 4)] == ["move 1"] * 3
    time.sleep(.6)
    assert pool.free.qsize() == 2 and arm.stats["decisions"] == 4


def test_abort_ends_only_its_own_search(pool):
    arm = L.Arm(pool, "a", None, False)
    out, threads = together(arm, b=(2, 3), c=(2, 3))
    late, waiting = together(arm, d=(.1, 10))  # no worker is free
    pool.abort("d")
    pool.abort("b")
    for t in threads + waiting:
        t.join()
    assert "abort" in out["b"][0] and out["b"][1] < 1.5 and out["c"][0] == "move 1" and "nobody waits" in late["d"][0]
    assert pool.free.qsize() == 2 and not pool.running and not pool.gone


def test_stuck_and_busy(pool):
    arm = L.Arm(pool, "a", None, False)
    r, took = go(arm, -1, "stuck", 1)
    assert "stuck" in r and took < 2.5
    time.sleep(.6)
    assert pool.free.qsize() == 2  # started again
    out, threads = together(arm, e=(1.5, 3), f=(1.5, 3))
    assert "busy" in go(arm, .1, "g", 2)[0]
    for t in threads:
        t.join()
    assert out["e"][0] == out["f"][0] == "move 1"
