"""Honest one-turn search for a real client (poke-env 0.16): the player records its battle's raw message stream, and at each
move request a Node host rebuilds a Showdown battle from that stream alone (importer.js), draws 16 worlds and scores each
plausible move by the network's critic after one exact turn, as in honest.py. Forced switches and roots the importer
cannot build are played by the raw network. Nothing but the player's own stream reaches the search."""
from __future__ import annotations

import asyncio
import json
import math
import os
import re
import subprocess
import threading
import time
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
        return "/choose " + self.choice if self.choice else ""  # poke-env sends nothing for an empty message


class HonestSearcher:
    def __init__(self, net, *, universes=16, tau=0.01, min_prob=0.01, temperature=0.5, seed=0, device="cpu", search=True):
        self.net, self.universes, self.tau, self.min_prob, self.temperature = net, universes, tau, min_prob, temperature
        self.seed, self.device, self.search, self.n = seed, device, search, 0
        self.stats = {"decisions": 0, "searched": 0, "changed": 0, "fallbacks": 0, "crashes": 0, "killed": 0, "skipped": 0, "no_clock": 0}
        self.raw = {}  # raw["choice"]: what the network alone plays, known before the search starts
        self.start()

    def start(self):
        self.proc = subprocess.Popen([os.environ.get("PORYGON_NODE", "node"), str(Path(__file__).with_name("host.js"))],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.host = Host(self.proc, bool(getattr(self.net, "own_tera_visible", False)))

    def decide(self, stream, focal, username, seconds=None) -> str:
        """`seconds`: with less than 2 left the network alone plays (this search takes about one and cannot be cut)."""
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
        self.raw["choice"] = host.call("echoice", batch=[{"id": root, "action": action}])[0]["choice"]
        menu = [(int(x), float(q)) for x, q in zip(legal, p) if q >= self.min_prob]
        if self.search and r["move"] and len(menu) >= 2 and (seconds is None or seconds >= 2):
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


TIME_LEFT = re.compile(r"Time left: (\d+) sec this turn")  # sent to each player alone, right after its request, while the battle timer runs


def allowance(left) -> float:
    """Seconds for a decision when the server's clock gives us `left` for it. Showdown adds 10 a turn to a bank of at most 300: at 56 or less this spends
    no more than it gets, so the bank settles there and a battle of any length can be played. Without a reading: well under the 10."""
    return 4.0 if left is None else 8 + (left - 40) / 8 if left >= 40 else left / 5


class HonestPlayer(Player):
    def __init__(self, searcher: HonestSearcher, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prepare(searcher)

    def prepare(self, searcher):
        self.searcher, self.stats = searcher, searcher.stats
        self.streams: dict[str, list[str]] = defaultdict(list)
        self.asked: dict[str, float] = {}  # when the battle's latest request came
        self.same: set[str] = set()  # battles whose latest request only corrects the one before (a trapped switch): the clock runs on, the server does not tell it again
        self.clock: dict[str, tuple[float, int]] = {}  # when the server last told the time left, and what
        self.over: set[str] = set()  # battles with a result; poke-env reads it only after the decision in progress
        # One host pipe per searcher: a decision still running when its battle ends must not overlap the next battle's (FPFREE: 375 crashes).
        self.lock = threading.Lock()
        if (client := getattr(self, "ps_client", None)) is not None:
            handle = client._handle_message

            async def hear_first(message):  # poke-env keeps a battle's messages waiting while we decide, and the clock comes in its own message after the request
                self.hear(message)
                await handle(message)

            client._handle_message = hear_first

    def hear(self, message):
        if not message.startswith(">battle"):
            return
        now, (room, *lines) = time.monotonic(), message.split("\n")
        tag = room[1:].strip()
        for line in lines:
            if line.startswith("|request|{"):
                self.asked[tag] = now
                (self.same.add if json.loads(line[9:]).get("update") else self.same.discard)(tag)
            elif line.startswith("|inactive|") and (left := TIME_LEFT.match(line[10:])):
                self.clock[tag] = now, int(left[1])
            elif line.startswith("|inactiveoff|"):
                self.clock.pop(tag, None)
            elif line.startswith("|win|") or line == "|tie" or line.startswith("|tie|"):
                self.over.add(tag)

    def ended(self, battle):
        return battle.finished or battle.battle_tag in self.over

    def decide(self, battle, raw, until, *args):
        """In a thread. `raw` gets the network's own choice as soon as it is known; `until`: when the search must end (time.monotonic())."""
        with self.lock:
            if self.ended(battle) or raw.get("late"):
                return None
            self.searcher.raw = raw
            try:
                if self.searcher.proc.poll() is not None:
                    self.searcher.start()
                    if raw.get("late"):  # the watchdog gave up while the host started
                        return None
                return self.searcher.decide(*args, until - time.monotonic())
            except Exception:
                self.searcher.proc.kill()  # half an answer may be in its pipe, and worlds in its memory: the next decision starts a fresh host
                self.searcher.proc.wait()
                raise

    async def _handle_battle_message(self, split_messages):
        tag = split_messages[0][0].lstrip(">").strip()
        lines = ["|".join(m) for m in split_messages[1:] if m and len(m) > 1 and m[1] not in SERVER_ONLY]
        if lines and not tag.startswith("game"):
            self.streams[tag].append("\n".join(lines))
        await super()._handle_battle_message(split_messages)

    async def time_left(self, tag, asked):
        """(seconds, whether the server's clock showed them for this request). Within half a second of nothing: what the last reading leaves if all the time since was ours, or None."""
        for _ in range(50):
            when, left = self.clock.get(tag, (-math.inf, None))
            if when >= asked:
                return left, True
            if left is not None and tag in self.same:
                return max(left - (time.monotonic() - when), 0), True
            await asyncio.sleep(.01)
        self.stats["no_clock"] += 1
        return (None if left is None else max(left - (time.monotonic() - when), 0)), False

    async def choose_move(self, battle):
        tag, focal, raw = battle.battle_tag, 0 if battle.player_role == "p1" else 1, {}
        if self.ended(battle):  # poke-env asks again when the server rejects a choice that came after the end; nobody waits for that answer
            return RawOrder("")
        stream, asked = list(self.streams[tag]), self.asked.get(tag, time.monotonic())
        left, told = await self.time_left(tag, asked)
        share = allowance(left) if told else min(allowance(None), allowance(left))
        start = time.monotonic() if tag in self.same else asked  # `left` counts from here
        patience = start + min(2 * share + 10, left - 6 if left and left > 12 else 60 if left is None else left / 2) - time.monotonic()  # a host that hangs must not cost the game
        try:
            choice = await asyncio.wait_for(asyncio.to_thread(self.decide, battle, raw, start + share, stream, focal, self.username), max(patience, 0))
        except Exception as e:  # noqa: BLE001 - never stall the battle timer
            raw["late"] = True
            ours = self.searcher.raw is raw  # not if it never started: no time was left, or it still waits for another battle's decision
            self.stats["crashes" if not isinstance(e, asyncio.TimeoutError) else "killed" if ours else "skipped"] += 1
            if ours:
                self.searcher.proc.kill()
            print(f"honest search failed in {tag} with {left} s on the clock: {e!r}", flush=True)
            choice = raw.get("choice")
            if choice is None and not self.ended(battle):
                return self.choose_random_move(battle)
        print(f"decision {tag} turn {battle.turn} left {left if told else f'{left} (not told)'} took {time.monotonic() - asked:.1f}")
        return RawOrder("" if self.ended(battle) else choice or "default")
