"""Replay recorded arena games (arena.py's streams/) offline: at every decision compare the network's policy on the simulator-side
observation (what the search uses) with its policy on poke-env's, and print the critic's win probability against the result.

    python -m scripts.pkmnbot.replay_check NET STREAM.json.gz..."""
import asyncio
import gzip
import json
import sys

import numpy as np
from poke_env import AccountConfiguration
from poke_env.player import Player
from porygon.v2.model import load
from porygon.v2.player import policy_probs
from scripts.netv2_ledger.extplayer import SERVER_ONLY, HonestSearcher
from scripts.netv2_ledger.honest import evaluate

NAME = "femito-porygon"
net = load(sys.argv[1], "cpu")
searcher = HonestSearcher(net)


class Both(Player):
    def choose_move(self, battle):
        focal = 0 if battle.player_role == "p1" else 1
        r = searcher.host.call("ext", batch=[{"id": "x", "stream": self.stream, "focal": focal, "username": NAME}])[0]
        if "error" in r:
            self.rows.append((battle.turn, None, None, r["error"][:200]))
            return self.choose_random_move(battle)
        legal, p, v, _ = evaluate(net, searcher.host, [r["obs"]], "cpu", 0.5, aux=True)[0]
        searcher.host.call("eforget", batch=[{"id": "x"}])
        q, _ = policy_probs(net, battle, 0.5)
        full = np.zeros_like(q)
        full[legal] = p
        self.rows.append((battle.turn, float(np.abs(full - q).sum() / 2), v, None))
        return self.choose_random_move(battle)


async def play(path):
    pl = Both(account_configuration=AccountConfiguration(NAME, None), battle_format="gen9randombattle", start_listening=False, log_level=40)
    pl.rows, pl.stream, result = [], [], None

    async def nothing(*_, **__):
        pass
    pl.ps_client.send_message = nothing
    for _, text in json.load(gzip.open(path, "rt")):
        if text.startswith("ANSWER"):
            continue
        split = [x.split("|") for x in text.split("\n")]
        split = [split[0]] + [m for m in split[1:] if not (len(m) > 1 and m[1] in ("title", "error"))]
        lines = ["|".join(m) for m in split[1:] if len(m) > 1 and m[1] not in SERVER_ONLY]
        if lines:
            pl.stream.append("\n".join(lines))
        for m in split:
            if len(m) > 2 and m[1] == "win":
                result = float(m[2] == NAME)
        await pl._handle_battle_message(split)
    d = [r[1] for r in pl.rows if r[1] is not None]
    vs = [r[2] for r in pl.rows if r[2] is not None]
    print(json.dumps({"game": path.rsplit("-", 1)[-1], "won": result, "decisions": len(pl.rows), "failed": [r for r in pl.rows if r[3]][:3],
                      "policy_distance_mean": round(float(np.mean(d)), 4), "max": round(max(d), 4), "differ": sum(x > .02 for x in d),
                      "v_start": round(vs[0], 3), "v_mid": round(vs[len(vs) // 2], 3), "v_end": round(vs[-1], 3), "v_mean": round(float(np.mean(vs)), 3)}), flush=True)
    return result, vs

for f in sys.argv[2:]:
    asyncio.run_coroutine_threadsafe(play(f), __import__("poke_env.concurrency", fromlist=["POKE_LOOP"]).POKE_LOOP).result(300)
import os; os._exit(0)
