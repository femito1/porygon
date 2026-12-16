"""PREREG.md: choose how far to trust the opponent's choices (lambda) on the development games, or score one lambda on the test games.
python score.py FOLDER_OF_PARTS [LAMBDA]"""
import glob
import gzip
import json
import sys

import numpy as np

GRID, EPS, MISS = (0, .1, .2, .35, .5, .75, 1.0), .05, .02


def main():
    rows, seen = {g: [] for g in GRID}, [0, 0]
    size, spread = {g: [] for g in GRID}, []
    for f in sorted(glob.glob(sys.argv[1] + "/*.jsonl.gz")):
        for x in map(json.loads, gzip.open(f, "rt")):
            p = np.array(x["likely"], float).reshape(len(x["past"]), len(x["teams"]), 2).mean(2) if x["past"] else np.zeros((0, len(x["teams"])))
            n = np.array(x["options"], float).reshape(p.shape)
            e = np.log((1 - EPS) * p + EPS / n)
            e = np.where(np.isfinite(e), e, np.nan)
            usable = np.isfinite(e).all(1)  # an earlier request counts only if every team could be put there
            seen = [seen[0] + usable.sum(), seen[1] + len(usable)]
            e = e[usable]
            total = e.sum(0) if len(e) else np.zeros(p.shape[1])
            nxt, legal = np.array(x["next"], float).mean(1), np.nanmean(np.array(x["legal"], float))
            there = np.isfinite(nxt)
            if there.sum() < 2:
                continue
            spread.append(total.std())
            has = []  # (kind, for each team whether it holds what was revealed later)
            teams = [{m[0]: m for m in t} for t in x["teams"]]
            for key, m in x["later"].items():
                if m["new"]:
                    has.append(("species", np.array([key in t for t in teams], float)))
                    continue
                for v in m["moves"]:
                    has.append(("move", np.array([key in t and v in t[key][1] for t in teams], float)))
                for j, c in ((2, "item"), (3, "ability"), (4, "tera")):
                    if c in m:
                        has.append((c, np.array([key in t and t[key][j] == "".join(ch for ch in m[c].lower() if ch.isalnum()) for t in teams], float)))
            for key, m in (x.get("real") or {}).items():  # our own games: every real move not shown yet, whether or not it was ever revealed
                has += [("real", np.array([key in t and v in t[key][1] for t in teams], float)) for v in m["moves"] if v not in x["shown"][key]]
                for v in {v for t in teams if key in t for v in t[key][1]} - set(x["shown"][key]):  # every move that some drawn set holds: false hopes count too
                    has.append(("cand" if v in m["moves"] else "cand-", np.array([key in t and v in t[key][1] for t in teams], float)))
            for g in GRID:
                w = np.exp(g * (total - total.max()))
                size[g].append(w.sum() ** 2 / (w ** 2).sum())
                q = (w * np.where(there, nxt, 0)).sum() / (w * there).sum()
                rows[g].append((x["file"], x["foe"], x["turn"], -np.log((1 - EPS) * q + EPS / legal), [(k.rstrip("-"), -np.log(1 - (1 - MISS) * (w * h).sum() / w.sum() - MISS / 10 if k.endswith("-") else (1 - MISS) * (w * h).sum() / w.sum() + MISS / 10)) for k, h in has]))
    base = rows[0]
    games, inv = np.unique([r[0] for r in base], return_inverse=True)
    boot = np.random.default_rng(0).multinomial(len(games), np.full(len(games), 1 / len(games)), size=4000)
    print(len(games), "games", len(base), "positions; spread of the log evidence between teams", round(float(np.mean(spread)), 2), f"; {100 * seen[0] / seen[1]:.1f}% of the earlier requests usable")

    def show(name, g, pick):
        s = np.zeros((3, len(games)))
        for i, r, b in zip(inv, rows[g], base, strict=True):
            for now, was in zip(pick(r), pick(b), strict=True):
                s[:, i] += now, was, 1
        if not s[2].sum():
            return
        rel = 100 * (1 - s[0].sum() / s[1].sum())
        z = 100 * (1 - (boot @ s[0]) / (boot @ s[1]))
        print(f"  {name:22s} n {int(s[2].sum()):6d}  log loss {s[1].sum() / s[2].sum():.4f} -> {s[0].sum() / s[2].sum():.4f}  better by {rel:+.2f}% [{np.quantile(z, .025):+.2f}, {np.quantile(z, .975):+.2f}]")

    sets = ("move", "item", "ability", "tera")
    for g in GRID[1:] if len(sys.argv) < 3 else (float(sys.argv[2]),):
        print(f"lambda {g}: effective teams {np.mean(size[g]):.1f}")
        show("next order", g, lambda r: [r[3]])
        show("sets (all kinds)", g, lambda r: [v for k, v in r[4] if k in sets])
        for k in (*sets, "species", "real", "cand"):
            show("  " + k, g, lambda r, k=k: [v for c, v in r[4] if c == k])
        if len(sys.argv) > 2:
            for foe in sorted({r[1] for r in base if r[1]}):
                show(f"next, {foe[:16]}", g, lambda r, foe=foe: [r[3]] if r[1] == foe else [])
                show(f"sets, {foe[:16]}", g, lambda r, foe=foe: [v for k, v in r[4] if k in sets] if r[1] == foe else [])


if __name__ == "__main__":
    main()
