"""python score.py OUT PAIRS PER SEED NET_A NET_CONTROL OPPONENT [--no-rule]   the rule of PREREG.md, printed only if every registered game is there.
OUT/{rare,control}/shard-KKKK/ as published by eval.sh: games.jsonl (spd_h2h rows), meta.json (its settings), nets.sha256 (hashes of both nets before and after play).
A void or cut-off game counts one half, as registered, and more than 1 in 1,000 of them is a fault. Anything missing, played with other nets, settings, code or seeds: exit 1 with the reason and no number.
Score per pair: the arm's mean over the two games (win 1, tie or void 0.5). rare - control joined by pair, in points, with the 95% interval of the pair differences."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def words(seed, pair, which):
    """seedWords of scripts/wsp/spd_host.js: the battle's seed (0) and both team seeds (1, 2) of a pair"""
    m = 2**64 - 1
    x = ((seed << 40 | pair << 2 | which) + 0x9e3779b97f4a7c15) & m
    x = (x ^ x >> 30) * 0xbf58476d1ce4e5b9 & m
    x = (x ^ x >> 27) * 0x94d049bb133111eb & m
    x ^= x >> 31
    return [x >> s & 0xffff for s in (0, 16, 32, 48)]


def arm(d, pairs, per, seed, net, opp):
    def need(ok, why):
        if not ok:
            raise SystemExit(f"NOT SCORED: {d}: {why}")
    out, void, code, hashes = {}, 0, set(), [sha(net), sha(opp)]
    need(sorted(p.name for p in Path(d).glob("shard-*")) == [f"shard-{k:04d}" for k in range(pairs // per)], "other shards than the registered ones")
    for k in range(pairs // per):
        s = Path(d) / f"shard-{k:04d}"
        m = json.loads((s / "meta.json").read_text())
        want = {"a": f"v2:{net},temperature=0.5", "b": f"v2:{opp},temperature=0.5", "format": "gen9randombattle", "seed": seed, "shard": k, "first": k * per, "end": (k + 1) * per, "pairs": per, "status": "done",
                "games": 2 * per, "encoder": "v2", "max_turns": 1000}
        need(not (bad := [f"{x} is {m.get(x)!r}" for x, v in want.items() if m.get(x) != v]), f"shard {k}: {'; '.join(bad)}")
        need((s / "nets.sha256").read_text().split() == hashes * 2, f"shard {k}: other nets")
        code.add((m["versions"]["spd_host_sha1"], m["versions"]["spd_h2h_sha1"], m["versions"]["pokemon_showdown_commit"]))
        rows = [json.loads(line) for line in (s / "games.jsonl").read_text().splitlines()]
        need([r["pair"] for r in rows] == list(range(k * per, (k + 1) * per)), f"shard {k}: other pairs")
        for r in rows:
            g = r["games"]
            need(r["exp"] == m["exp"] and len(g) == 2 and all(x["winner"] in ("A", "B", "tie") and not ((x["void"] or x["truncated"]) and x["winner"] != "tie") for x in g), f"pair {r['pair']}: wrong experiment, or a void game with a winner")
            need([r["seed"], *r["team_seed"]] == [words(seed, r["pair"], w) for w in range(3)], f"pair {r['pair']}: not the battle and teams of this pair and seed")
            void += sum(x["void"] or x["truncated"] for x in g)
            need(r["score"] == np.mean([1.0 if x["winner"] == "A" else 0.0 if x["winner"] == "B" else 0.5 for x in g]), f"pair {r['pair']}: score and winners disagree")
            out[r["pair"]] = r
    need(len(code) == 1, "played by different code")
    need(void <= pairs * 2 / 1000, f"{void} void or cut-off games")
    return out, code, void


def main(argv):
    rule = "--no-rule" not in argv
    out, pairs, per, seed, net, control, opp = [x for x in argv if x != "--no-rule"]
    pairs, per, seed = int(pairs), int(per), int(seed)
    (rare, c1, v1), (ctrl, c2, v2) = arm(f"{out}/rare", pairs, per, seed, net, opp), arm(f"{out}/control", pairs, per, seed, control, opp)
    if c1 != c2:
        raise SystemExit("NOT SCORED: the arms differ in code")
    a, c = (np.array([r[p]["score"] for p in range(pairs)]) * 100 for r in (rare, ctrl))
    d = a - c
    half = 1.96 * d.std(ddof=1) / np.sqrt(pairs)
    print(f"{pairs} pairs in each arm; void or cut-off games: rare {v1}, control {v2}")
    print(f"rare {a.mean():.2f}, control {c.mean():.2f}; rare - control {d.mean():+.2f} [{d.mean() - half:+.2f}, {d.mean() + half:+.2f}] points")
    print("no rule for this one" if not rule else "PASS" if d.mean() - half > 0 and d.mean() >= 1 else "FUTILE" if d.mean() + half < 1 else "OPEN")


if __name__ == "__main__":
    main(sys.argv[1:])
