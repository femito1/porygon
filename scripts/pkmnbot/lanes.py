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

READY_S, OVER_S, DROP_S = 240, 12, 3  # seconds for a worker to load; after a search's own deadline, and after an abort, before the worker counts as stuck


class Lane:
    """One worker process, used by one thread at a time. Only answer() ever waits for it, and only as long as it is told to: writing is done by a thread of its own, because a worker
    that has stopped reading blocks whoever writes to it, and with the pipe's lock in the wrong hands every battle would stand still (found by Codex)."""

    def __init__(self, spec: dict):
        self.spec, self.n = spec, 0
        self.start()

    def start(self) -> None:
        self.attach(subprocess.Popen([sys.executable, "-m", "scripts.pkmnbot.lanes", json.dumps(self.spec)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True))

    def attach(self, proc) -> None:
        self.proc, self.outbox, self.answers = proc, queue.SimpleQueue(), queue.Queue()
        threading.Thread(target=self.read, args=(proc, self.answers), daemon=True).start()
        threading.Thread(target=self.write, args=(proc, self.outbox), daemon=True).start()

    @staticmethod
    def read(proc, answers) -> None:
        for line in proc.stdout:
            answers.put(json.loads(line))
        answers.put({"ended": True})

    @staticmethod
    def write(proc, outbox) -> None:
        try:
            while (message := outbox.get()) is not None:
                proc.stdin.write(json.dumps(message) + "\n")
                proc.stdin.flush()
        except (OSError, ValueError):
            pass  # it has ended: answer() hears of it from read()

    def ask(self, question: dict) -> int:
        self.n += 1
        self.outbox.put({"id": self.n, **question})
        return self.n

    def drop(self, n: int) -> None:
        self.outbox.put({"abort": n})
        self.answers.put({"dropped": n})

    def answer(self, key: str, value, seconds: float) -> dict:
        """The answer with this key and value; queue.Empty: the worker is stuck."""
        end = time.monotonic() + seconds
        while True:
            a = self.answers.get(timeout=max(end - time.monotonic(), .001))
            if a.get("ended"):
                raise RuntimeError("the search worker ended")
            if a.get(key) == value:
                return a
            if a.get("dropped") == value:
                end = min(end, time.monotonic() + DROP_S)

    def kill(self) -> None:
        self.proc.kill()
        self.outbox.put(None)


class Ticket:
    """One call of decide(). Two calls may have the same owner: after a reconnect the arena asks the same question again while the old search is still ending."""

    def __init__(self, owner):
        self.owner, self.lane, self.n, self.gone = owner, None, None, False


class Lanes:
    def __init__(self, count: int, arms: dict, seed: int, say):
        self.say, self.free, self.guard = say, queue.Queue(), threading.Lock()  # guard: held for moments only, never while waiting for a worker
        self.tickets: set[Ticket] = set()
        self.closed = False
        self.lanes = [Lane({"arms": arms, "seed": seed + k}) for k in range(count)]
        for lane in self.lanes:
            lane.answer("ready", True, READY_S)
            self.free.put(lane)

    def take(self, seconds: float) -> Lane:
        end = time.monotonic() + seconds
        while True:
            try:
                lane = self.free.get(timeout=max(end - time.monotonic(), .001))
            except queue.Empty:
                raise RuntimeError("every search worker is busy") from None
            if lane.proc.poll() is None:
                return lane
            threading.Thread(target=self.renew, args=(lane,), daemon=True).start()  # it died while nobody used it

    def decide(self, question: dict, owner, seconds: float) -> dict:
        ticket, lane, whole = Ticket(owner), None, False
        with self.guard:
            self.tickets.add(ticket)
        try:
            lane = self.take(.3 * seconds)
            with self.guard:  # the worker and the number of the question become known to abort() together, and stay
                if ticket.gone:
                    whole = True
                    raise RuntimeError("nobody waits for this search")
                ticket.lane, ticket.n = lane, lane.ask({**question, "seconds": seconds})
            answer = lane.answer("id", ticket.n, seconds + OVER_S)
            whole = True
            return answer
        except queue.Empty:
            raise RuntimeError("the search worker is stuck") from None
        finally:
            with self.guard:
                self.tickets.discard(ticket)  # from here on no abort can reach the worker on our account
            if lane is not None:
                if whole:
                    self.free.put(lane)
                else:
                    threading.Thread(target=self.renew, args=(lane,), daemon=True).start()

    def renew(self, lane: Lane) -> None:
        while not self.closed:
            self.say("a search worker is started again")
            lane.kill()
            lane.proc.wait()
            try:
                with self.guard:  # not between close() and the end of this process
                    if self.closed:
                        return
                    lane.start()
                lane.answer("ready", True, READY_S)
                return self.free.put(lane)
            except Exception as e:  # noqa: BLE001 - the other lanes play on
                self.say(f"a search worker does not start: {e!r}")
                time.sleep(20)

    def abort(self, owner=None) -> None:
        """End the searches of `owner`, or all of them. Returns at once: it is called from the connection's own loop."""
        with self.guard:
            for t in self.tickets:
                if owner in (None, t.owner) and not t.gone:
                    t.gone = True
                    if t.lane is not None:
                        t.lane.drop(t.n)

    def close(self) -> None:
        with self.guard:
            self.closed = True
            for lane in self.lanes:
                lane.kill()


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


def warm(search) -> None:
    import numpy as np
    import torch
    from porygon.v2.model import batch_to_tensors
    from porygon.v2.synthetic import synthetic_obs
    for x in [n for n in (search.net, getattr(search.searcher, "foe", {}).get("other")) if n is not None]:
        for rows in (1, 64, 512):
            with torch.no_grad():
                x(batch_to_tensors(synthetic_obs(9, rows, 1, np.random.default_rng(0)), next(x.parameters()).device), aux=False)["value"].cpu()


def work(spec: dict) -> None:
    out, pen = os.fdopen(os.dup(1), "w", buffering=1), threading.Lock()
    os.dup2(2, 1)  # whatever else prints must not get between the answers
    from scripts.pkmnbot.arena import searches_of
    searches, running = searches_of(spec["arms"], spec["seed"]), set()
    for s in searches.values():  # the first use of a network on a graphics card is slow: not in a battle, and for every arm alike
        warm(s)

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
        running.discard(q["id"])
        tell({"id": q["id"], **a, "stats": {k: n - stats[k] for k, n in s.stats.items() if n != stats[k]}, "why": dict(new - why if s.searcher is searcher else new)})

    def end(n: int) -> None:
        while n in running:  # again and again: the first abort may come before the search has begun
            for s in searches.values():
                s.abort(n)
            time.sleep(.05)

    tell({"ready": True})
    for line in sys.stdin:
        q = json.loads(line)
        if "abort" in q:
            threading.Thread(target=end, args=(q["abort"],), daemon=True).start()
        else:
            running.add(q["id"])
            threading.Thread(target=answer, args=(q,), daemon=True).start()  # so that an abort is heard
    for s in searches.values():  # the arena client has ended
        s.kill()
    os._exit(0)


if __name__ == "__main__":
    work(json.loads(sys.argv[1]))
