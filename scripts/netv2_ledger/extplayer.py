"""Honest one-turn search for a real client (poke-env 0.16): the player records its battle's raw message stream, and at each
move request a Node host rebuilds a Showdown battle from that stream alone (importer.js), draws 16 worlds and scores each
plausible move by the network's critic after one exact turn, as in honest.py. Forced switches and roots the importer
cannot build are played by the raw network. Nothing but the player's own stream reaches the search."""
from __future__ import annotations

import asyncio
import os
import subprocess
import threading
from collections import defaultdict
from pathlib import Path

import numpy as np
from poke_env.player import Player
from poke_env.player.battle_order import BattleOrder
from scripts.netv2_ledger.honest import SEATS, evaluate
from scripts.netv2_ledger.ledger import Host, rng, words


class RawOrder(BattleOrder):
    def __init__(self, choice: str):
        self.choice = choice

    @property
    def message(self) -> str:
        return "/choose " + self.choice


class HonestSearcher:
    def __init__(self, net, *, universes=16, tau=0.01, min_prob=0.01, temperature=0.5, seed=0, device="cpu", search=True):
        self.net, self.universes, self.tau, self.min_prob, self.temperature = net, universes, tau, min_prob, temperature
        self.seed, self.device, self.search, self.n = seed, device, search, 0
        self.proc = subprocess.Popen([os.environ.get("PORYGON_NODE", "node"), str(Path(__file__).with_name("host.js"))],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.host = Host(self.proc, bool(getattr(net, "own_tera_visible", False)))
        self.stats = {"decisions": 0, "searched": 0, "changed": 0, "fallbacks": 0, "crashes": 0}

    def decide(self, stream, focal, username) -> str:
        self.n += 1
        root = f"r{self.n}"
        host = self.host
        r = host.call("ext", batch=[{"id": root, "stream": stream, "focal": focal, "username": username}])[0]
        if "error" in r:
            raise RuntimeError(r["error"])
        legal, p, _, opp = evaluate(self.net, host, [r["obs"]], self.device, self.temperature, aux=True)[0]
        g = rng(self.seed, 7, self.n)
        action = int(g.choice(legal, p=p))
        self.stats["decisions"] += 1
        menu = [(int(x), float(q)) for x, q in zip(legal, p) if q >= self.min_prob]
        if self.search and r["move"] and len(menu) >= 2:
            q = self.score(root, focal, menu, opp)
            if len(q) >= 2:
                best = max(q, key=lambda x: q[x][0] + self.tau * np.log(q[x][1]))
                self.stats["searched"] += 1
                self.stats["changed"] += best != action
                action = best
            else:
                self.stats["fallbacks"] += 1
        choice = host.call("echoice", batch=[{"id": root, "action": action}])[0]["choice"]
        host.call("eforget", batch=[{"id": root}])
        return choice

    def score(self, root, focal, menu, opp):
        host, forks = self.host, []
        for k in range(self.universes):
            common = {"root": root, "focal": focal, "probs": opp, "resample": True, "seed": words(self.seed, 3, self.n, k),
                      "worldSeed": words(self.seed, 5, self.n, k), "replySeed": words(self.seed, 6, self.n, k)}
            forks += [{"id": f"{root}:{x}:{k}", "action": x, **common} for x, _ in menu]
        values, bad = {}, set()
        kids = host.call("hfork", batch=forks)
        for c in kids:
            if c.get("sampled") is False or c.get("rejected"):
                bad.add(c["id"])
        step = 0
        while kids:
            live = []
            for c in kids:
                if "error" in c:
                    bad.add(c["id"])
                elif "terminal" in c:
                    values[c["id"]] = .5 if not c["terminal"] or c["winner"] not in SEATS else float(c["winner"] == SEATS[focal])
                else:
                    live.append(c)
            if not live:
                break
            kev = evaluate(self.net, host, [c["decisions"][0]["obs"] for c in live], self.device, self.temperature)
            done, go = [], []
            for c, ev in zip(live, kev, strict=True):
                if c["joint"]:
                    values[c["id"]] = ev[2]
                    done.append({"id": c["id"]})
                else:
                    k = int(c["id"].rsplit(":", 1)[1])
                    go.append({"id": c["id"], "choices": [{"side": focal, "action": int(rng(self.seed, 4, self.n, k, step).choice(ev[0], p=ev[1]))}]})
            if done:
                host.call("drop", batch=done)
            kids = host.call("step", batch=go) if go else []
            step += 1
        out = {}
        for x, prior in menu:
            v = [values.get(f"{root}:{x}:{k}") for k in range(self.universes) if f"{root}:{x}:{k}" not in bad]
            if len(v) == self.universes and None not in v:
                out[x] = (float(np.mean(v)), prior)
        return out


# server-only lines that a SimBattle stream (what the tracker was validated on) never contains
SERVER_ONLY = {"init", "title", "j", "J", "l", "L", "n", "N", "raw", "html", "uhtml", "uhtmlchange", "c", "c:", "chat", "t:",
               "inactive", "inactiveoff", "deinit", "noinit", "join", "leave", "name", "badge", "unlink", "hidelines", "debug",
               "notify", "tempnotify", "tempnotifyoff", "expire", "timestamp", "smogtours", "bigerror"}


class HonestPlayer(Player):
    def __init__(self, searcher: HonestSearcher, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.searcher = searcher
        self.streams: dict[str, list[str]] = defaultdict(list)
        self.stats = searcher.stats
        # One host pipe per searcher: a decision still running when its battle ends must not overlap the next battle's (FPFREE: 375 crashes).
        self.lock = threading.Lock()

    def decide(self, *args):
        with self.lock:
            return self.searcher.decide(*args)

    async def _handle_battle_message(self, split_messages):
        tag = split_messages[0][0].lstrip(">").strip()
        lines = ["|".join(m) for m in split_messages[1:] if m and len(m) > 1 and m[1] not in SERVER_ONLY]
        if lines and not tag.startswith("game"):
            self.streams[tag].append("\n".join(lines))
        await super()._handle_battle_message(split_messages)

    async def choose_move(self, battle):
        focal = 0 if battle.player_role == "p1" else 1
        stream = list(self.streams[battle.battle_tag])
        try:
            choice = await asyncio.to_thread(self.decide, stream, focal, self.username)
        except Exception as e:  # noqa: BLE001 - never stall the battle timer
            self.stats["crashes"] += 1
            print(f"honest search crashed in {battle.battle_tag}: {e!r}", flush=True)
            return self.choose_random_move(battle)
        return RawOrder(choice)
