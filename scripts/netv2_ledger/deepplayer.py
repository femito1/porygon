"""Playout search (deep.py) for a real client: the same interface as extplayer.HonestSearcher. At each decision the position is rebuilt from the
player's own message stream, hidden teams are drawn, and every plausible move is played on in the Rust simulator with the network on both sides.
Worlds come in chunks until `worlds` are done or the time is up; a chunk that is not finished by then is scored over the turns that all candidates of a world have reached."""
from __future__ import annotations

import contextlib
import os
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np
from porygon.v2.model import load
from scripts.netv2_ledger.deep import PackedHost, counterpart, evaluate, playouts
from scripts.netv2_ledger.ledger import rng


class DeepSearcher:
    """`weights`: weight of the mean win probability after 1, 2, 3 ... turns; its length is the depth. `finish`: play to the end of the battle, whose
    result is the only estimate. `other`: file of a second network that plays the simulated opponent in every odd world; `first`, `later`: the temperature of that
    opponent (deep.playouts). `counter`: also search the favourite move's other version, with or without Terastallizing, when it is below `min_prob` (deep.counterpart). `deduce`: the sets of the opposing
    Pokemon that have been seen are drawn by what the battle has shown of them (scripts/netv2_deduce)."""

    def __init__(self, net, *, weights=(1.0,), finish=False, worlds=128, chunk=32, seconds=12.0, replace=False, tau=0.01, min_prob=0.01,
                 temperature=0.5, seed=0, device="cpu", first=None, later=None, other=None, counter=False, deduce=False):
        self.counter = counter
        if deduce and "deduce" not in Path(__file__).with_name("host.js").read_text():
            raise RuntimeError("this host.js would drop the option deduce without a word")
        self.net, self.weights, self.finish, self.worlds, self.chunk, self.seconds = net, np.array(weights), finish, worlds, chunk, seconds
        self.replace, self.tau, self.min_prob, self.temperature, self.seed, self.device, self.n = replace, tau, min_prob, temperature, seed, device, 0
        self.foe = {"first": first, "later": later, "other": load(Path(other), device).eval() if other else None, **({"deduce": True} if deduce else {})}
        self.stats = {"decisions": 0, "searched": 0, "changed": 0, "fallbacks": 0, "crashes": 0, "killed": 0, "skipped": 0, "no_clock": 0, "worlds": 0, "cut_short": 0}
        self.why, self.raw = Counter(), {}  # raw["choice"]: what the network alone plays, known before the search starts
        self.start()

    def start(self):
        self.proc = subprocess.Popen([os.environ.get("PORYGON_NODE", "node"), str(Path(__file__).with_name("host.js"))],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.host = PackedHost(self.proc, bool(getattr(self.net, "own_tera_visible", False)), True)

    def decide(self, stream, focal, username, seconds=None) -> str:
        deadline = time.monotonic() + (self.seconds if seconds is None else min(self.seconds, seconds))
        self.n += 1
        root, host = f"r{self.n}", self.host
        try:
            return self.decide_at(root, stream, focal, username, deadline)
        finally:  # a crashed decision must not leave its battle in the host (FPFREE: one host killed for memory)
            with contextlib.suppress(Exception):
                host.call("eforget", batch=[{"id": root}])

    def decide_at(self, root, stream, focal, username, deadline) -> str:
        host = self.host
        r = host.call("ext", batch=[{"id": root, "stream": stream, "focal": focal, "username": username}])[0]
        if "error" in r:
            raise RuntimeError(r["error"])
        legal, p, _ = evaluate(self.net, host, [r["obs"]], self.device, self.temperature)[0]
        action = int(rng(self.seed, 7, self.n).choice(legal, p=p))
        self.stats["decisions"] += 1
        raw, self.raw["choice"] = action, host.call("echoice", batch=[{"id": root, "action": action}])[0]["choice"]
        menu = [(int(x), float(q)) for x, q in zip(legal, p) if q >= self.min_prob]
        extra = counterpart(legal, p, self.min_prob) if self.counter and r["move"] else []
        if len(menu) + len(extra) >= 2 and (r["move"] or (self.replace and r["faint"])):
            score = self.score(root, focal, menu + extra, r["turn"] + (not r["move"]), deadline)
            if score is None:
                self.stats["fallbacks"] += 1
            else:
                best = max(score, key=score.get)
                if len(menu) == 1 and best == menu[0][0]:
                    best = action  # nothing beat the only move above the cut: what was chosen without a search stands
                self.stats["searched"] += 1
                if extra:
                    self.stats["counterparts"] = self.stats.get("counterparts", 0) + 1
                    self.stats["counterparts played"] = self.stats.get("counterparts played", 0) + (best == extra[0][0])
                self.stats["changed"] += best != action
                action = best
        return self.raw["choice"] if action == raw else host.call("echoice", batch=[{"id": root, "action": action}])[0]["choice"]

    def score(self, root, focal, menu, turn, deadline):
        found, tried, longest = [], 0, 0.0
        while tried < self.worlds:
            t = time.monotonic()
            if t + longest > deadline:  # another chunk would not fit
                self.stats["cut_short"] += 1
                break
            n, cuts = min(self.chunk, self.worlds - tried), self.why["cut short"]
            q = playouts(self.net, self.host, {root: (focal, menu, (self.n, tried), turn)}, worlds=n, depth=400 if self.finish else len(self.weights),
                         temp=self.temperature, device=self.device, seed=self.seed, why=self.why, limit=4096, finish=self.finish, deadline=deadline, early=True, least=0, **self.foe)[root]
            longest, tried = max(longest, time.monotonic() - t), tried + n
            if q is not None and len(q[menu[0][0]]):
                found.append(q)
            if self.why["cut short"] > cuts:
                self.stats["cut_short"] += 1
                break
        n = sum(len(q[menu[0][0]]) for q in found)
        if 2 * n < tried or not n:  # the rule of the tested search, over all chunks together
            return None
        self.stats["worlds"] += n
        mean = {x: np.concatenate([q[x] for q in found]).mean(0) for x, _ in menu}
        return {x: float((mean[x][-1] if self.finish else mean[x] @ self.weights) + self.tau * np.log(max(p, 1e-12))) for x, p in menu}
