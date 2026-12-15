"""Playout search (deep.py) for a real client: the same interface as extplayer.HonestSearcher. At each decision the position is rebuilt from the
player's own message stream, hidden teams are drawn, and every plausible move is played on in the Rust simulator with the network on both sides.
Worlds come in chunks until `worlds` are done or `seconds` have passed, so a slow machine only searches less."""
from __future__ import annotations

import os
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scripts.netv2_ledger.deep import PackedHost, evaluate, playouts
from scripts.netv2_ledger.ledger import rng


class DeepSearcher:
    """`weights`: weight of the mean win probability after 1, 2, 3 ... turns; its length is the depth. `finish`: play to the end of the battle, whose
    result is the only estimate."""

    def __init__(self, net, *, weights=(1.0,), finish=False, worlds=128, chunk=32, seconds=12.0, replace=False, tau=0.01, min_prob=0.01,
                 temperature=0.5, seed=0, device="cpu"):
        self.net, self.weights, self.finish, self.worlds, self.chunk, self.seconds = net, np.array(weights), finish, worlds, chunk, seconds
        self.replace, self.tau, self.min_prob, self.temperature, self.seed, self.device, self.n = replace, tau, min_prob, temperature, seed, device, 0
        self.proc = subprocess.Popen([os.environ.get("PORYGON_NODE", "node"), str(Path(__file__).with_name("host.js"))],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.host = PackedHost(self.proc, bool(getattr(net, "own_tera_visible", False)), True)
        self.stats = {"decisions": 0, "searched": 0, "changed": 0, "fallbacks": 0, "crashes": 0, "worlds": 0, "cut_short": 0}
        self.why = Counter()

    def decide(self, stream, focal, username) -> str:
        start = time.monotonic()
        self.n += 1
        root, host = f"r{self.n}", self.host
        r = host.call("ext", batch=[{"id": root, "stream": stream, "focal": focal, "username": username}])[0]
        if "error" in r:
            raise RuntimeError(r["error"])
        legal, p, _ = evaluate(self.net, host, [r["obs"]], self.device, self.temperature)[0]
        action = int(rng(self.seed, 7, self.n).choice(legal, p=p))
        self.stats["decisions"] += 1
        menu = [(int(x), float(q)) for x, q in zip(legal, p) if q >= self.min_prob]
        if len(menu) >= 2 and (r["move"] or (self.replace and max(legal) < 6)):
            score = self.score(root, focal, menu, r["turn"] + (not r["move"]), start)
            if score is None:
                self.stats["fallbacks"] += 1
            else:
                best = max(score, key=score.get)
                self.stats["searched"] += 1
                self.stats["changed"] += best != action
                action = best
        choice = host.call("echoice", batch=[{"id": root, "action": action}])[0]["choice"]
        host.call("eforget", batch=[{"id": root}])
        return choice

    def score(self, root, focal, menu, turn, start):
        found, longest = [], 0.0
        for c in range(0, self.worlds, self.chunk):
            t = time.monotonic()
            if c and t - start + longest > self.seconds:  # another chunk may not fit
                self.stats["cut_short"] += 1
                break
            q = playouts(self.net, self.host, {root: (focal, menu, (self.n, c), turn)}, worlds=self.chunk, depth=400 if self.finish else len(self.weights),
                         temp=self.temperature, device=self.device, seed=self.seed, why=self.why, limit=4096, finish=self.finish)[root]
            longest = max(longest, time.monotonic() - t)
            if q is not None:
                found.append(q)
            elif not found:
                return None
        n = sum(len(q[menu[0][0]]) for q in found)
        self.stats["worlds"] += n
        mean = {x: np.concatenate([q[x] for q in found]).mean(0) for x, _ in menu}
        return {x: float((mean[x][-1] if self.finish else mean[x] @ self.weights) + self.tau * np.log(p)) for x, p in menu}
