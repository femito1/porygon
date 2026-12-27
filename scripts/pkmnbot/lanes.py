"""Several searches at a time for arena.py (--lanes N): N worker processes ("lanes"), each with its own networks and simulator hosts for every arm, so that a battle does not wait for
another battle's search and Python's one-thread limit does not matter. Any lane plays any arm: which arm has more battles at the moment cannot make one arm slower than the other.

    python -m scripts.pkmnbot.lanes SPEC    # a worker; started by Lanes

Worker, stdin, one JSON a line: {"id", "arm", "stream", "focal", "username", "seconds"} or {"abort": id}; stdout: {"ready": true}, then {"id", "choice" or "error", "stats", "why"} (growth of the totals)."""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections import Counter
from types import SimpleNamespace

READY_S, OVER_S = 240, 12  # seconds for a worker to load; after a search's own deadline before the worker counts as stuck


class Lane:
    """One worker process, used by one thread at a time."""

    def __init__(self, spec: dict):
        self.spec, self.n, self.pen = spec, 0, threading.Lock()
        self.start()

    def start(self) -> None:
        self.proc = subprocess.Popen([sys.executable, "-m", "scripts.pkmnbot.lanes", json.dumps(self.spec)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.answers = queue.Queue()
        threading.Thread(target=self.read, args=(self.proc, self.answers), daemon=True).start()

    @staticmethod
    def read(proc, answers) -> None:
        for line in proc.stdout:
            answers.put(json.loads(line))
        answers.put({"ended": True})

    def write(self, message: dict) -> None:
        with self.pen:
            self.proc.stdin.write(json.dumps(message) + "\n")
            self.proc.stdin.flush()

    def wait(self, key: str, value, seconds: float) -> dict:
        end = time.monotonic() + seconds
        while True:
            a = self.answers.get(timeout=max(end - time.monotonic(), .001))  # queue.Empty: stuck
            if a.get("ended"):
                raise RuntimeError("the search worker ended")
            if a.get(key) == value:
                return a

    def ask(self, question: dict, seconds: float) -> dict:
        self.n += 1
        self.write({"id": self.n, **question})
        return self.wait("id", self.n, seconds)

    def abort(self) -> None:
        try:
            self.write({"abort": self.n})
        except OSError:
            pass  # it has ended: ask() will hear of it


class Lanes:
    def __init__(self, count: int, arms: dict, seed: int, say):
        self.say, self.free, self.guard = say, queue.Queue(), threading.Lock()
        self.running: dict = {}  # owner -> its lane, or None while it waits for one
        self.gone: set = set()  # owners that gave up
        self.lanes = [Lane({"arms": arms, "seed": seed + k}) for k in range(count)]
        for lane in self.lanes:
            lane.wait("ready", True, READY_S)
            self.free.put(lane)

    def decide(self, question: dict, owner, seconds: float) -> dict:
        with self.guard:
            self.running[owner] = None
        lane, whole = None, False
        try:
            end = time.monotonic() + .3 * seconds
            while lane is None:
                try:
                    lane = self.free.get(timeout=max(end - time.monotonic(), .001))
                except queue.Empty:
                    raise RuntimeError("every search worker is busy") from None
                if lane.proc.poll() is not None:  # it died while nobody used it
                    threading.Thread(target=self.renew, args=(lane,), daemon=True).start()
                    lane = None
            with self.guard:
                if owner in self.gone:
                    whole = True
                    raise RuntimeError("nobody waits for this search")
                self.running[owner] = lane
            answer = lane.ask({**question, "seconds": seconds}, seconds + OVER_S)
            whole = True
            return answer
        except queue.Empty:
            raise RuntimeError("the search worker is stuck") from None
        finally:
            with self.guard:
                self.running.pop(owner, None)
                self.gone.discard(owner)
            if lane is not None:
                if whole:
                    self.free.put(lane)
                else:
                    threading.Thread(target=self.renew, args=(lane,), daemon=True).start()

    def renew(self, lane: Lane) -> None:
        while True:
            self.say("a search worker is started again")
            lane.proc.kill()
            lane.proc.wait()
            try:
                lane.start()
                lane.wait("ready", True, READY_S)
                return self.free.put(lane)
            except Exception as e:  # noqa: BLE001 - the other lanes play on
                self.say(f"a search worker does not start: {e!r}")
                time.sleep(20)

    def abort(self, owner=None) -> None:
        """End the running search of `owner`, or all of them."""
        with self.guard:
            owners = [o for o in self.running if owner in (None, o)]
            self.gone.update(o for o in owners if self.running[o] is None)
            lanes = [self.running[o] for o in owners if self.running[o] is not None]
        for lane in lanes:
            lane.abort()


class Arm:
    """One arm as arena.py's player sees it: the interface of arena.Search, the work done by any free lane."""

    def __init__(self, lanes: Lanes, name: str, raw, sees: bool):
        self.lanes, self.name, self.raw, self.net = lanes, name, raw, SimpleNamespace(own_tera_visible=sees)
        self.stats, self.guard = Counter(decisions=0, searched=0, changed=0, fallbacks=0, crashes=0, worlds=0, cut_short=0), threading.Lock()
        self.searcher = SimpleNamespace(stats=self.stats, why=Counter())

    def decide(self, stream, focal, username, owner, seconds) -> str:
        a = self.lanes.decide({"arm": self.name, "stream": stream, "focal": focal, "username": username}, owner, seconds)
        with self.guard:
            self.stats.update(a["stats"])
            self.searcher.why.update(a["why"])
        if "error" in a:
            raise RuntimeError(a["error"])
        return a["choice"]

    def abort(self, owner=None) -> None:
        self.lanes.abort(owner)


def work(spec: dict) -> None:
    out, pen = os.fdopen(os.dup(1), "w", buffering=1), threading.Lock()
    os.dup2(2, 1)  # whatever else prints must not get between the answers
    from scripts.pkmnbot.arena import searches_of
    searches = searches_of(spec["arms"], spec["seed"])

    def tell(message: dict) -> None:
        with pen:
            out.write(json.dumps(message) + "\n")

    def answer(q: dict) -> None:
        s = searches[q["arm"]]
        searcher, stats, why = s.searcher, Counter(s.stats), Counter(getattr(s.searcher, "why", {}))
        try:
            a = {"choice": s.decide(q["stream"], q["focal"], q["username"], q["id"], q["seconds"])}
        except Exception as e:  # noqa: BLE001 - the player falls back on the raw network
            a = {"error": f"{type(e).__name__} {str(e)[:300]}"}
        new = Counter(getattr(s.searcher, "why", {}))
        tell({"id": q["id"], **a, "stats": {k: n - stats[k] for k, n in s.stats.items() if n != stats[k]}, "why": dict(new - why if s.searcher is searcher else new)})

    tell({"ready": True})
    for line in sys.stdin:
        q = json.loads(line)
        if "abort" in q:
            for s in searches.values():
                s.abort(q["abort"])
        else:
            threading.Thread(target=answer, args=(q,), daemon=True).start()  # so that an abort is heard
    for s in searches.values():  # the arena client has ended
        s.kill()
    os._exit(0)


if __name__ == "__main__":
    work(json.loads(sys.argv[1]))
