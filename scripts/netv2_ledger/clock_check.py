"""The client's clock against a real Showdown server with the battle timer on (Codex R66, claim 1): python -m scripts.netv2_ledger.clock_check PORT GAMES OUT.
No network and no search: the searchers spend all the time they are given and more. `spend`: to the limit plus 1.3 s (the worst overrun measured). `hang`: every fifth
decision waits until its host is killed. `wild`: as `spend`, with random switches, which the server often rejects or corrects (a trapped Pokemon).
Passes if no game is lost on the clock and the server's reading reaches the decision it belongs to."""
import asyncio
import json
import random
import sys
import threading
import time

from poke_env import AccountConfiguration
from poke_env.player import RandomPlayer
from scripts.netv2_ledger.extplayer import HonestPlayer
from scripts.vs_foulplay import local_server


class Proc:
    def __init__(self):
        self.dead = threading.Event()

    def kill(self):
        self.dead.set()

    def poll(self):
        return -9 if self.dead.is_set() else None

    def wait(self):
        self.dead.wait()


class Spender:
    def __init__(self, kind, seed):
        self.kind, self.dice, self.n, self.raw = kind, random.Random(seed), 0, {}
        self.stats = {"crashes": 0, "killed": 0, "no_clock": 0, "starts": 0}
        self.start()

    def start(self):
        self.proc = Proc()
        self.stats["starts"] += 1

    def decide(self, stream, focal, username, seconds):
        self.n += 1
        self.raw["choice"] = "default"
        if self.kind == "hang" and self.n % 5 == 0:
            self.proc.dead.wait()
            raise RuntimeError("simulator host stopped")
        time.sleep(max(min(seconds, 30), 0) + 1.3)
        return f"switch {self.dice.randint(2, 6)}" if self.kind == "wild" and self.dice.random() < .5 else "default"


class Watched(HonestPlayer):
    """Writes down what the server said and when, beside what the client made of it."""

    def __init__(self, searcher, out, **kwargs):
        super().__init__(searcher, **kwargs)
        self.out, self.truth = out, {}

    def note(self, **row):
        print(json.dumps({"player": self.username, "at": round(time.time(), 2), **row}), file=self.out, flush=True)

    def hear(self, message):
        super().hear(message)
        room, *lines = message.split("\n")
        for x in lines:
            if x.startswith(("|inactive|", "|inactiveoff|", "|error|", "|win|", "|tie", "|-message|")):
                self.note(kind="line", room=room[1:], line=x)

    async def time_left(self, tag, asked):
        left, told = await super().time_left(tag, asked)
        self.note(kind="clock", room=tag, left=left, told=told, same=tag in self.same, waited=round(time.monotonic() - asked, 3))
        self.truth[tag] = left
        return left, told

    async def choose_move(self, battle):
        t, turn = time.monotonic(), battle.turn
        order = await super().choose_move(battle)
        took, left = time.monotonic() - t, self.truth.get(battle.battle_tag)
        self.note(kind="decision", room=battle.battle_tag, turn=turn, force=bool(battle.force_switch), took=round(took, 2), margin=None if left is None else round(left - took, 2))
        return order


class Opponent(RandomPlayer):
    """Turns the timer on at its first decision, as Foul Play does."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.on = set()

    def choose_move(self, battle):
        order = super().choose_move(battle)

        async def first():
            if battle.battle_tag not in self.on:
                self.on.add(battle.battle_tag)
                await self.ps_client.send_message("/timer on", battle.battle_tag)
            return order
        return first()


async def main(port, games, path):
    common = dict(battle_format="gen9randombattle", server_configuration=local_server(port), max_concurrent_battles=1, log_level=40)
    with open(path, "x") as out:
        ours = [Watched(Spender(k, i), out, account_configuration=AccountConfiguration(f"cc{k}{i}", None), **common) for i, k in enumerate(["spend"] * 4 + ["hang"] * 3 + ["wild"] * 5)]
        foes = [Opponent(account_configuration=AccountConfiguration(f"foe{i}", None), **common) for i in range(len(ours))]

        async def series(a, b):  # one game after the other, as in vs_foulplay.py
            for _ in range(games):
                await a.battle_against(b, n_battles=1)
        await asyncio.gather(*(series(a, b) for a, b in zip(ours, foes, strict=True)))
        for a in ours:
            a.note(kind="end", won=a.n_won_battles, finished=a.n_finished_battles, **a.stats)


def report(path):
    rows = [json.loads(x) for x in open(path)]
    for k in ("spend", "hang", "wild"):
        mine = [r for r in rows if r["player"].startswith("cc" + k)]
        clock, dec = [r for r in mine if r["kind"] == "clock"], [r for r in mine if r["kind"] == "decision"]
        late = [r["line"] for r in mine if r["kind"] == "line" and "lost due to inactivity" in r["line"] and r["player"] in r["line"]]
        margin = [r["margin"] for r in dec if r["margin"] is not None]
        print(f"{k}: {sum(r['finished'] for r in mine if r['kind'] == 'end')} games, {len(dec)} decisions, lost on the clock {len(late)}, told {sum(r['told'] for r in clock)} of {len(clock)} "
              f"(corrected requests {sum(r['same'] for r in clock)}), longest wait for the clock {max((r['waited'] for r in clock if r['told']), default=None)} s, "
              f"least left at an answer {min(margin, default=None)} s, least told {min((r['left'] for r in clock if r['left'] is not None), default=None)} s, "
              f"not told at {[(r['left'], r['waited']) for r in clock if not r['told']][:6]}, errors {sum(r['kind'] == 'line' and r['line'].startswith('|error|') for r in mine)}")


if __name__ == "__main__":
    if len(sys.argv) > 2:
        asyncio.run(main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]))
    report(sys.argv[-1])
