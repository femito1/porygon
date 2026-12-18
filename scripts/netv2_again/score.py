"""AGAIN (PREREG.md): does letting our simulated self search again next turn change which move is best now? All values in hundredths of a win.
python scripts/netv2_again/score.py OUT.jsonl [OUT.jsonl ...]"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

LINE, FOLDS, DRAWS = .27, 5, 4_000
WORKERS = 4
WORLDS = np.array([64, 64, 16, 16])
FROZEN = {"finalists": 3, "outer": 16, "inner": 16, "inner_depth": 4, "dice": 2, "depth": 8, "seed": 9121900, "games": 1250, "workers": WORKERS,
          "list": "429734d8d460cbb3cb864f3af5def060bc98f4213676ed802d68514c0e28d4bc", "net": "363404a17d7a25278196abe9b08306a19fb118f5f75dca00fd1dc1d197f5f834",
          "p4": "48926a2c88fe211aaa71b44d267eed3f1512033c14030ff2e2badf4407cae16d"}
ARMS = {"searched follow-up": 4, "network's favourite": 3}  # column of a row; 2 is the draw that our playouts use


def position(r, arm):
    """(q1, q2, c0, c1) over the finalists, best by Q1 first, in hundredths."""
    q = [np.array([r[k][str(a)] for a in r["best"]]) for k in ("q1", "q2")]
    c = [np.array([np.mean([x[arm] - x[2] for x in r[k] if x[1] == a]) for a in r["best"]]) for k in ("c0", "c1")]
    return [100 * x for x in (*q, *c)]


def analyse(xs, games, seed=0, lost=None):
    """Means and 95% intervals of: gain with the shrunk correction, with the correction as measured, correction of the old pick, its true variance between finalists, share of picks that change, the factor s; and
    the gain bounds for the observed picks if missing judging worlds are filled with extreme values. Pick with one set of worlds, judge with Q2 and the other set, both ways round. s, the
    part of a measured correction that is real, is the covariance of the two sets over the variance of one between the finalists of a position; it comes from the other folds of games, anew in every draw."""
    names = sorted(set(games))
    at = {g: j for j, g in enumerate(names)}
    who, G, n = np.array([at[g] for g in games]), len(names), len(xs)
    fold = np.random.default_rng(seed).permutation(G) % FOLDS
    d = [(a - a.mean(), b - b.mean()) for _, _, a, b in xs]
    cov, var, free = np.array([(a @ b, (a @ a + b @ b) / 2, len(a) - 1) for a, b in d], float).T
    wide = max(len(a) for a, _ in d)
    q1, q2, c0, c1 = (np.stack([np.pad(x[j], (0, wide - len(x[j])), constant_values=-1e9 if j == 0 else 0) for x in xs]) for j in range(4))
    old, all_, own = np.argmax(q1, 1), np.arange(n), (c0[:, 0] + c1[:, 0]) / 2
    lost = np.zeros((n, 4)) if lost is None else np.array(lost, float)

    def pick(s):
        """Gain, share of changed picks and gain bounds, per position. Ties prefer higher Q1, then the earlier listed move."""
        out = np.zeros((4, n))
        for mine, judge, gone in ((c0, c1, lost[:, 3]), (c1, c0, lost[:, 2])):
            new = np.argmax(q1 + s[:, None] * mine, 1)
            changed = new != old
            q_gap, c_gap = q2[all_, new] - q2[all_, old], judge[all_, new] - judge[all_, old]
            q_missing, c_missing = lost[:, 1] / WORLDS[1], gone / WORLDS[2]
            kept = q_gap * (1 - q_missing) + c_gap * (1 - c_missing)
            extreme = changed * (100 * q_missing + 175 * c_missing)  # two moves can differ by ±100 in Q2 and ±175 in correction
            out[0] += (q_gap + c_gap) / 2
            out[1] += changed / 2
            out[2] += (kept - extreme) / 2
            out[3] += (kept + extreme) / 2
        return out

    def once(w):
        w = w[who]
        s = np.array([np.clip((w * (fold[who] != f)) @ cov / max(1e-12, (w * (fold[who] != f)) @ var), 0, 1) for f in range(FOLDS)])
        a, b = pick(s[fold[who]]), raw
        total = w.sum()
        return np.array([w @ a[0] / total, w @ b[0] / total, w @ own / total, w @ cov / max(1, w @ free), w @ a[1] / total, s.mean(), w @ a[2] / total, w @ a[3] / total])
    raw = pick(np.ones(n))
    draws = np.random.default_rng(seed + 1).multinomial(G, np.full(G, 1 / G), DRAWS)
    boot = np.array([once(w.astype(float)) for w in draws])
    return once(np.ones(G)), *np.percentile(boot, [2.5, 97.5], 0)


def read_rows(paths, names, frozen):
    if len(paths) != WORKERS or len(names) != frozen["games"] or len(set(names)) != len(names):
        raise ValueError("expected four workers and the complete registered list")
    if hashlib.sha256("\n".join(names).encode()).hexdigest() != frozen["list"]:
        raise ValueError("wrong game manifest")
    rows, seen = [], set()
    for path in paths:
        with open(path) as f:
            config = json.loads(f.readline())
            part = list(map(json.loads, f))
        worker = config.get("worker")
        if type(worker) is not int or worker not in range(WORKERS) or worker in seen or config != {"kind": "config", "worker": worker, **frozen}:
            raise ValueError(f"{path}: wrong worker, settings, networks or game manifest")
        if [r["game"] for r in part] != names[worker::WORKERS]:
            raise ValueError(f"{path}: expected every assigned game once, in order")
        seen.add(worker)
        rows.extend(part)
    return rows


def main():
    names = json.loads(Path(__file__).with_name("games.json").read_text())
    rows = read_rows(sys.argv[1:], names, FROZEN)
    ok = [r for r in rows if r["status"] == "ok"]
    failed = len(rows) - len(ok)
    print(dict(Counter(r["status"].split(":")[0] for r in rows)), f"games without a measured position: {failed} of {len(rows)}")
    if 20 * failed > len(rows):
        print("NO VERDICT: more than 5% of games lack a measured position")
        return
    lost = np.array([r["lost"] for r in ok])
    if lost.dtype.kind not in "iu" or lost.shape != (len(ok), 4) or (lost < 0).any() or (lost[:, :2] > 8).any() or (lost[:, 2:].sum(1) > 4).any():
        raise ValueError("invalid lost-world counts")
    for r in ok:
        for part in range(2):
            c = r[f"c{part}"]
            pairs = [(x[0], x[1]) for x in c]
            worlds = {w for w, _ in pairs}
            if (len(worlds) != WORLDS[2 + part] - r["lost"][2 + part] or not worlds <= set(range(16 * part, 16 * (part + 1)))
                    or len(pairs) != len(set(pairs)) or set(pairs) != {(w, a) for w in worlds for a in r["best"]}):
                raise ValueError(f"{r['game']}: incomplete correction rows")
    share = lost.mean(0) / WORLDS
    print("share of worlds lost in measured positions, Q1 Q2 c0 c1:", share.round(5),
          f"; follow-ups without a search: {np.mean([r['unsearched'] for r in ok]):.2f} a position")
    if (50 * lost.sum(0) > WORLDS * len(ok)).any():
        print("NO VERDICT: more than 2% of worlds lost in a batch")
        return
    games, verdict = [r["game"] for r in ok], ""
    for name, arm in ARMS.items():
        m, low, high = analyse([position(r, arm) for r in ok], games, lost=lost)
        print(f"\n{name} instead of a draw: {len(ok)} positions, {len(set(games))} games")
        for j, what in enumerate(("GAIN, shrunk correction", "gain, correction as measured", "correction of the old pick", "true variance of the correction", "share of picks that change", "factor s", "gain with worst judging worlds", "gain with best judging worlds")):
            print(f"   {what:32s} {m[j]:+.3f} [{low[j]:+.3f}, {high[j]:+.3f}]")
        if arm == 4:
            verdict = "GO" if low[6] > LINE else "DROP" if high[7] < LINE else "OPEN"
    print("\nVERDICT:", verdict)


if __name__ == "__main__":
    main()
