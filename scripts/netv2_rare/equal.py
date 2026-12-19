"""Exploratory: gate 'critic after 2 turns in sampled worlds prefers a' with 8 worlds from one opponent or spread over several; judged in the true battle."""
import glob, json, sys
import numpy as np
pos = json.load(open(sys.argv[1])); info = pos["positions"]; nlow = sum(not x["top"] for x in info.values())
top, C, T, BV, AV = [], [], [], [], []
for path in sorted(glob.glob(sys.argv[2])):
    with open(path) as f:
        seed = json.loads(f.readline())["seed"]
        for line in f:
            if not line.endswith("\n"): break
            r = json.loads(line)
            if r["kind"] != "root" or "t" not in r or "w" not in r: continue
            i = info[f"{seed}:{r['id']}"]
            if any(r["t"]["ends"][str(r[m])][1] for m in "ab") or len(i["ra"]) < 8: continue
            at = lambda t: t[min(1, len(t) - 1)]
            kw, kt = np.array(r["w"]["k"]), np.array(r["t"]["k"])
            c = np.array([at(x) - at(y) for x, y in zip(r["w"]["ta"], r["w"]["tb"])]); a, b = np.array(r["t"]["ra"], float), np.array(r["t"]["rb"], float)
            cc = np.full((3, 8), np.nan)
            for o in range(3): x = c[kw % 3 == o][:8]; cc[o, :len(x)] = x
            if min((kt % 3 == o).sum() for o in range(3)) < 4 or np.isnan(cc).sum(1).max() > 4: continue
            top.append(i["top"]); C.append(cc); T.append([(a - b)[kt % 3 == o].mean() for o in range(3)]); AV.append([a[kt % 3 == o].mean() - i["v"] for o in range(3)]); BV.append([b[kt % 3 == o].mean() - i["v"] for o in range(3)])
top, C, T, AV, BV = np.array(top), np.array(C), 100 * np.array(T), 100 * np.array(AV), 100 * np.array(BV)
w = np.where(top, pos["high"] / top.sum(), pos["others"] / (~top).sum()); w /= w.mean(); n = len(top); print(n, "positions; top", top.sum())
print("top tenth, S/P4/G9s: a-v", AV[top].mean(0).round(2), "b-v", BV[top].mean(0).round(2), "a-b", T[top].mean(0).round(2))
g = np.random.default_rng(0); F = ["S", "P4", "G9s"]
def mean(parts):  # parts: {opponent: worlds}; a fresh choice of worlds in each position
    s = [C[np.arange(n)[:, None], o, np.argsort(g.random((n, 8)), 1)[:, :m]] for o, m in parts.items()]
    return np.nanmean(np.concatenate(s, 1), 1)
gates = {"S 8": {0: 8}, "P4 8": {1: 8}, "G9s 8": {2: 8}, "S4+P4 4": {0: 4, 1: 4}, "S4+G9s 4": {0: 4, 2: 4}, "P4 4+G9s 4": {1: 4, 2: 4}, "S2 P4 3 G9s 3": {0: 2, 1: 3, 2: 3}, "all 24": {0: 8, 1: 8, 2: 8}}
bs = [np.concatenate([g.choice(np.flatnonzero(top), top.sum()), g.choice(np.flatnonzero(~top), (~top).sum())]) for _ in range(1000)]
won = {}
for k, p in gates.items():
    won[k] = np.mean([np.where((mean(p) > 0)[:, None], T, 0) for _ in range(10)], 0)
ci = lambda x: f"{np.average(x, weights=w):+.2f} [{np.quantile(q := [np.average(x[i], weights=w[i]) for i in bs], .025):+.2f}, {np.quantile(q, .975):+.2f}]"
for k, x in won.items(): print(f"{k:15s} mean {ci(x.mean(1))} | judged against " + "  ".join(f"{F[o]} {ci(x[:, o])}" for o in range(3)))
print("equal worlds, judged only against the opponent NOT used:")
print("  on G9s: S4+P4 4 minus S 8", ci((won["S4+P4 4"] - won["S 8"])[:, 2])); print("  on P4: S4+G9s 4 minus S 8", ci((won["S4+G9s 4"] - won["S 8"])[:, 1]))
print("  on S: S4+P4 4 minus S 8", ci((won["S4+P4 4"] - won["S 8"])[:, 0]))
