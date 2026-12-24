"""score.py EVAL_DIR : the rule of PREREG.md. EVAL_DIR/bNN/CELL/shard-*/games.jsonl. With blocks 1..5 only it prints s and n, and the verdict if n = 5."""
import hashlib
import json
import math
import sys
from pathlib import Path

E, N, PER, N0, CAP, DELTA, TA, TB = Path(sys.argv[1]).resolve(), 20000, 2000, 5, 16, 1.0, 2.132, 0.941
TG = 3.961  # Student, 4 degrees of freedom, one-sided 5% shared between the six guards
CODE = set()
H2H = {"9b2c31c873c3", "586041655f2e"}  # the match program as registered, and with the repair of 2026-12-24 (PREREG.md)
W = E.parents[2]
PLAYED = {"P4": W / "pkmnbot/P4.pt", "G9s": W / "runs/g9s-parked/final_model.pt", "G9P4": W / "council/transfer-20261216/g9p4-3085.pt"}
OPP = {"P4": "48926a2c88fe211aaa71b44d267eed3f1512033c14030ff2e2badf4407cae16d", "G9s": "f0cacfd680b28b0a151f2d4860d4f91e6a175825aff28574d30e4f25fe376e1d", "G9P4": "d4cab2e4988a70aeb09ee170860a1c2fc41eb521139aa37723c7be72cc78d1b5"}
DECIDING = ["O-P4", "O-G9s", "H-G9s", "S-P4"]
CELLS = DECIDING + ["H-P4", "S-G9s", "H-O", "S-O", "O-G9P4", "H-G9P4", "S-G9P4"]


def need(ok, why):
    if not ok:
        raise SystemExit(f"NOT SCORED: {why}")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def words(seed, pair, which):
    """seedWords of scripts/wsp/spd_host.js: the battle's seed (0) and both team seeds (1, 2) of a pair"""
    m = 2**64 - 1
    x = ((seed << 40 | pair << 2 | which) + 0x9E3779B97F4A7C15) & m
    x = (x ^ x >> 30) * 0xBF58476D1CE4E5B9 & m
    x = (x ^ x >> 27) * 0x94D049BB133111EB & m
    x ^= x >> 31
    return [x >> s & 0xFFFF for s in (0, 16, 32, 48)]


def cell(b, name):
    """Win rate in points of one cell (void or cut-off games count one half). Every shard must be the registered one: networks, seeds, teams, settings, code, winners."""
    arm, opp = name.split("-")
    nets = [E.parent / f"runs/b{b:02d}-{arm}/final.pt", E.parent / f"runs/b{b:02d}-O/final.pt" if opp == "O" else None]
    hashes = [sha(nets[0]), sha(nets[1]) if nets[1] else OPP[opp]]
    files = [nets[0], nets[1] or PLAYED[opp]]
    for suffix, seed in (("", 8300000 + 1000 * b), (".replay", 8300500 + 1000 * b)):
        d = E / f"b{b:02d}" / (name + suffix)
        need(sorted(p.name for p in d.glob("shard-*")) == [f"shard-{k:04d}" for k in range(N // PER)], f"{d}: other shards than the registered ones")
        total, void = 0.0, 0
        exp = hashlib.sha1(json.dumps([[str(x.resolve()), 0.5] for x in files] + ["gen9randombattle", seed]).encode()).hexdigest()[:12]  # exp_id of spd_h2h.py
        for k in range(N // PER):
            s = d / f"shard-{k:04d}"
            m = json.loads((s / "meta.json").read_text())
            want = {"format": "gen9randombattle", "seed": seed, "shard": k, "first": k * PER, "end": (k + 1) * PER, "pairs": PER, "status": "done", "games": 2 * PER, "encoder": "v2", "max_turns": 1000}
            need(not (bad := [f"{x} is {m.get(x)!r}" for x, v in want.items() if m.get(x) != v]), f"{s}: {'; '.join(bad)}")
            need([m["a"], m["b"]] == [f"v2:{x},temperature=0.5" for x in files], f"{s}: other players")
            need(m["exp"] == exp, f"{s}: experiment id")
            need((s / "nets.sha256").read_text().split() == hashes * 2, f"{s}: other networks")
            CODE.add((m["versions"]["spd_host_sha1"], m["versions"]["spd_h2h_sha1"], m["versions"]["pokemon_showdown_commit"]))
            rows = [json.loads(line) for line in (s / "games.jsonl").read_text().splitlines()]
            need([r["pair"] for r in rows] == list(range(k * PER, (k + 1) * PER)), f"{s}: other pairs")
            for r in rows:
                g = r["games"]
                need(r["exp"] == m["exp"] and len(g) == 2, f"{s} pair {r['pair']}: other experiment")
                need(all(x["winner"] in ("A", "B", "tie") and not ((x["void"] or x["truncated"]) and x["winner"] != "tie") for x in g), f"{s} pair {r['pair']}: winner")
                need([r["seed"], *r["team_seed"]] == [words(seed, r["pair"], w) for w in range(3)], f"{s} pair {r['pair']}: other battle or teams")
                need(r["score"] == sum({"A": 1.0, "B": 0.0, "tie": 0.5}[x["winner"]] for x in g) / 2, f"{s} pair {r['pair']}: score and winners disagree")
                total += r["score"]
                void += sum(bool(x["void"] or x["truncated"]) for x in g)
        need(len({(host, ps) for host, _, ps in CODE}) == 1 and {h2h for _, h2h, _ in CODE} <= H2H, "played by different code")
        if void <= 0.01 * 2 * N:
            return 100 * total / N
        print(f"b{b:02d} {name}{suffix}: {void} void games" + ("" if suffix else ", the replay counts"))
    raise SystemExit(f"NOT SCORED: b{b:02d} {name}: no valid play")


def stats(x):
    m = sum(x) / len(x)
    return m, math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1))


def rule(L, s):
    n = min(CAP, max(N0, math.ceil((TA + TB) ** 2 * s * s / DELTA**2)))
    if len(L) < n:
        return n, None, None, None
    m, h = sum(L[:n]) / n, TA * s / math.sqrt(n)
    return n, m, h, "YES" if m - h > 0 else "NO" if m + h < DELTA else "OPEN"


if __name__ == "__main__":
    blocks = len([d for d in E.glob("b??") if d.is_dir()])
    need(blocks >= N0, "blocks 1 to 5 first")
    X = [{c: cell(b, c) for c in CELLS} for b in range(1, blocks + 1)]
    half = {"human kind -> scratch judge": [x["H-G9s"] - x["O-G9s"] for x in X], "scratch kind -> human judge": [x["S-P4"] - x["O-P4"] for x in X]}
    L = [(a + b) / 2 for a, b in zip(*half.values())]
    s = stats(L[:N0])[1]
    n, m, h, verdict = rule(L, s)
    print(f"spread of the first {N0} blocks s = {s:.3f}; blocks needed n = {n}; blocks played {blocks}")
    if verdict is None:
        raise SystemExit(0)
    X = X[:n]
    print(f"M = {m:+.2f}, h = {h:.2f}: {verdict}" + (" (smaller than 1 point)" if verdict == "YES" and m + h < DELTA else ""))
    print("per block:", " ".join(f"{v:+.2f}" for v in L[:n]))

    def line(name, x):  # like the main rule: the spread of the first five blocks, the mean of all n
        a, e = stats(x)[0], stats(x[:N0])[1] / math.sqrt(n)
        print(f"  {name:44s} {a:+.2f}  one-sided 95% bounds [{a - TA * e:+.2f}, {a + TA * e:+.2f}], guard bound {a + TG * e:+.2f}")
        return a - TA * e, a + TG * e

    halves = [line(k, x[:n]) for k, x in half.items()]
    guards = [line(f"{a} against O, minus 50", [x[f"{a}-O"] - 50 for x in X]) for a in "HS"]
    guards += [line(f"{a} - O vs G9P4", [x[f"{a}-G9P4"] - x["O-G9P4"] for x in X]) for a in "HS"]
    line("learned its own stranger: H - O vs P4", [x["H-P4"] - x["O-P4"] for x in X])
    line("learned its own stranger: S - O vs G9s", [x["S-G9s"] - x["O-G9s"] for x in X])
    if verdict == "YES":
        print("BLOCKED by a guard" if min(g for _, g in guards + halves) < 0 else "guards passed: stage 2")
        print("carries over in both directions" if min(lo for lo, _ in halves) > 0 else "carries over on average; not shown in both directions")
