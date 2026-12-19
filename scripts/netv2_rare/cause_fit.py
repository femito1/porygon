"""CAUSE-PREREG.md, test B: the registered numbers. usage: cause_fit.py POSITIONS.json 'JUDGED_GLOB' [NETWORK_PREDICTIONS.npz]
A position counts if every one of the six cells has at least 4 of its 8 pairs. Cells are halved by pair (even, odd). Position weights undo the choice of the sample."""
import glob, hashlib, json, sys
from math import erf
import numpy as np

FOES = ("S", "P4", "G9s")


def load(positions, pattern):
    pos = json.load(open(positions)); info = pos["positions"]; n_low = sum(not x["top"] for x in info.values())
    rows, out = [], {"few pairs": 0, "refused": 0}
    for path in sorted(glob.glob(pattern)):
        with open(path) as f:
            seed = json.loads(f.readline())["seed"]
            for line in f:
                if not line.endswith("\n"): break
                r = json.loads(line)
                if r["kind"] != "root": continue
                i = info[f"{seed}:{r['id']}"]
                if any(r["t"]["ends"][str(r[m])][1] for m in "ab") if "t" in r else False: out["refused"] += 1; continue
                z = np.full((2, 3, 2), np.nan); ab = np.full((3, 2), np.nan); n = np.zeros((2, 3)); cr = np.full((2, 3, 4), np.nan)
                for c, cell in enumerate("wt"):
                    if cell not in r: continue
                    k = np.array(r[cell]["k"]); d = np.subtract(r[cell]["ra"], r[cell]["rb"])
                    at = lambda t, j: t[min(j, len(t) - 1)]  # noqa: E731
                    v = np.array([[at(x, j) - at(y, j) for j in (0, 1, 3, 7)] for x, y in zip(r[cell]["ta"], r[cell]["tb"])])
                    for o in range(3):
                        s = k % 3 == o; n[c, o] = s.sum()
                        if n[c, o] < 4: continue
                        h = (k // 3) % 2
                        for j in (0, 1):
                            if (s & (h == j)).any(): z[c, o, j] = d[s & (h == j)].mean()
                        cr[c, o] = v[s].mean(0)
                        if c: ab[o] = np.array(r[cell]['ra'])[s].mean(), np.array(r[cell]['rb'])[s].mean()
                if np.isnan(z).any() or len(i["ra"]) < 8: out["few pairs"] += 1; continue  # 8 old pairs, as in lessons.py: one position has 6
                rows.append((f"{seed}:{r['id']}", i["top"], z, cr, i["lead"], np.subtract(i["ra"], i["rb"]), ab, (i["v"], i["pb"])))
    top = np.array([r[1] for r in rows])
    w = np.where(top, pos["high"] / max(top.sum(), 1), pos["others"] / max((~top).sum(), 1)); w = w / w.mean()  # the kept ones stand for all test positions
    print({"kept": len(rows), **out, "top": int(top.sum())})
    return [r[0] for r in rows], top, w, *(100 * np.array([r[k] for r in rows], float) for k in (2, 3, 4, 5, 6, 7))


def cov(x, y, w):
    x, y = x - np.average(x, weights=w), y - np.average(y, weights=w)
    return np.average(x * y, weights=w)


def numbers(top, w, z, cr, lead, old, ab, vp, half, pred=None):
    W, T = z[:, 0], z[:, 1]; mw, mt = W.mean(2), T.mean(2); O = range(3); pairs = [(o, p) for o in O for p in O if o != p]
    r = {}
    vt = [cov(T[:, o, 0], T[:, o, 1], w) for o in O]; vw = [cov(W[:, o, 0], W[:, o, 1], w) for o in O]
    r["true sd T " + "/".join(FOES)] = np.sqrt(np.maximum(vt, 0)); r["true sd W"] = np.sqrt(np.maximum(vw, 0))
    r["mean T"] = np.average(mt, axis=0, weights=w); r["mean W"] = np.average(mw, axis=0, weights=w)
    r["opponent agreement"] = np.mean([cov(mt[:, o], mt[:, p], w) / np.sqrt(abs(vt[o] * vt[p])) for o, p in pairs if o < p])
    r["agreement S-P4, S-G9s, P4-G9s"] = np.array([cov(mt[:, o], mt[:, p], w) / np.sqrt(abs(vt[o] * vt[p])) for o, p in ((0, 1), (0, 2), (1, 2))])
    c = [cov(mw[:, o], mt[:, o], w) for o in O]
    r["cov(W,T) / var W (1 = the sampled worlds are calibrated)"] = np.sum(c) / np.sum(vw)
    r["knowable share if calibrated"] = np.sum(c) / np.sum(vt); r["knowable share, lower bound (squared correlation)"] = np.sum(c) ** 2 / np.sum(vw) / np.sum(vt)
    k2 = np.mean([cov(mw[:, o], mt[:, p], w) for o, p in pairs]); r["general and knowable: covariance, share of var T"] = np.array([k2, k2 / np.mean(vt)])
    m, sd = np.average(mt, weights=w, axis=0).mean(), np.sqrt(max(k2, 1e-9)); u = m / sd
    r["ceiling (normal)"] = sd * np.exp(-u * u / 2) / np.sqrt(2 * np.pi) + m * (1 + erf(u / np.sqrt(2))) / 2
    t3 = mt.mean(1); gate = lambda g: np.average(np.where(g, t3, 0), weights=w)  # noqa: E731  one gate, judged against all three opponents
    X = np.c_[np.ones(len(w)), mw.mean(1), np.nan_to_num(cr[:, 0][:, :, [0, 2, 3]].mean(1)), lead, np.maximum(lead - 5, 0), np.maximum(lead - 12, 0)]; got = []
    for h in (half, ~half):  # a linear guess from the sampled worlds (results, critic) and the search lead, fitted on the other half of the positions
        A = X[~h] * w[~h, None]; M = A.T @ X[~h]; g = X[h] @ np.linalg.solve(M + 1e-6 * np.diag(np.diag(M)) + 1e-9 * np.eye(len(M)), A.T @ t3[~h])
        got.append(np.average(np.where(g > 0, t3[h], 0), weights=w[h]))
    r["won by a linear guess"] = np.mean(got)
    r["won where the mean of the 24 W pairs is above 0"] = gate(mw.mean(1) > 0); r["won where the search lead is above 0"] = gate(lead > 0)
    for j, t in enumerate((1, 2, 4, 8)):
        r[f"won where S's critic after {t} turns in W prefers a; minus the search lead > 0"] = np.array([gate(cr[:, 0, :, j].mean(1) > 0), gate(cr[:, 0, :, j].mean(1) > 0) - gate(lead > 0)])
    for j, t in enumerate((1, 2, 4, 8)):  # S's critic after t turns in the sampled worlds of opponent o against T of the same opponent; the halves of T give its true variance
        e = cr[:, 0, :, j]; r[f"critic after {t} turns in W: corr with T, slope"] = np.array([np.mean([cov(e[:, o], mt[:, o], w) / np.sqrt(abs(vt[o]) * cov(e[:, o], e[:, o], w)) for o in O]), np.mean([cov(e[:, o], mt[:, o], w) / cov(e[:, o], e[:, o], w) for o in O])])
    sure = vp[:, 1] > 70; r["opponent agreement where b has 70% or more"] = np.mean([cov(mt[sure, o], mt[sure, p], w[sure]) / np.sqrt(abs(cov(T[sure, o, 0], T[sure, o, 1], w[sure]) * cov(T[sure, p, 0], T[sure, p, 1], w[sure]))) for o, p in pairs if o < p])
    A, B = ab[:, :, 0] - vp[:, :1], ab[:, :, 1] - vp[:, :1]  # results minus the critic at the root
    r["between opponents: cov(a,a'), cov(b,b'), cov(a,b')"] = np.array([np.mean([cov(x[:, o], y[:, p], w) for o, p in pairs]) for x, y in ((A, A), (B, B), (A, B))])
    r["top tenth: a minus v, b minus v"] = np.array([A[top].mean(), B[top].mean()])
    r["foresight ratio (2 turns / 8 turns)"] = r["critic after 2 turns in W: corr with T, slope"][0] / r["critic after 8 turns in W: corr with T, slope"][0]
    r["top tenth of the search lead: mean T"] = mt[top].mean(0); r["top tenth: T_P4 - T_S/2, T_G9s - T_S/2"] = mt[top, 1:].mean(0) - mt[top, 0].mean() / 2
    r["top tenth: mean W"] = mw[top].mean(0); r["top tenth: lead"] = lead[top].mean()
    for name, p in (("search lead", lead), *([("network", pred)] if pred is not None else [])):
        gen = np.mean([cov(mt[:, o], mt[:, q], w) for o, q in pairs]); r[f"{name}: share of the part all opponents agree on, of var T_S"] = np.array([cov(p, t3, w) ** 2 / cov(p, p, w) / gen, cov(p, mt[:, 0], w) ** 2 / cov(p, p, w) / vt[0]])
    return r


def main():
    ids, top, w, z, cr, lead, old, ab, vp = load(sys.argv[1], sys.argv[2]); pred = None
    if len(sys.argv) > 3:
        f = np.load(sys.argv[3]); at = dict(zip(f["games"].tolist(), 100 * (f["delta-0"] + f["delta-1"]) / 2)); pred = np.array([at[g] for g in ids])
    half = np.array([int(hashlib.sha256(g.encode()).hexdigest()[:8], 16) % 2 == 0 for g in ids])  # a position drawn twice by the bootstrap stays on one side
    a = (top, w, z, cr, lead, old, ab, vp, half); r = numbers(*a, pred); g = np.random.default_rng(0)
    bs = [numbers(*(x[i] for x in a), None if pred is None else pred[i]) for i in (np.concatenate([g.choice(np.flatnonzero(top), top.sum()), g.choice(np.flatnonzero(~top), (~top).sum())]) for _ in range(1000))]  # both strata keep their sizes
    for k, v in r.items():
        lo, hi = np.nanquantile([b[k] for b in bs], [.025, .975], axis=0); print(f"{k}: " + ", ".join(f"{x:.3f} [{l:.3f}, {h:.3f}]" for x, l, h in zip(np.atleast_1d(v), np.atleast_1d(lo), np.atleast_1d(hi))))


if __name__ == "__main__":
    main()
