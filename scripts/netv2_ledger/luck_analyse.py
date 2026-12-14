"""Within-root variance of the final result, before and after subtracting the turns' luck."""
import argparse
import json

import numpy as np

CRITICS = {"seat one": (1, 0), "both seats": (.5, .5)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--boot", type=int, default=4000)
    a = ap.parse_args()
    roots, broken, errors, skipped = [], 0, 0, 0
    for f in a.files:
        for line in open(f):
            r = json.loads(line)
            errors += r["kind"] == "error"
            skipped += r["kind"] == "skipped"
            if r["kind"] == "root":
                ok = [p for p in r["playouts"] if not p.get("broken")]
                broken += len(r["playouts"]) - len(ok)
                if len(ok) > 1:
                    roots.append((r["turn"], ok))
    K = len(roots[0][1][0]["luck"][0][1])
    arms = [(name, k) for name in CRITICS for k in (1, 2, 4, K)]
    stats, means = [], []  # per root: raw variance, then each arm's variance; per playout total luck per arm
    cov = []
    for _, ps in roots:
        z = np.array([p["result"] for p in ps])
        row, crow = [z.var(ddof=1)], []
        for name, k in arms:
            w = np.array(CRITICS[name])
            luck = np.array([sum(float(np.dot(w, real)) - float((np.array(u)[:k] @ w).mean()) for real, u in p["luck"]) for p in ps])
            row.append((z - luck).var(ddof=1))
            crow += [np.cov(z, luck)[0, 1], luck.var(ddof=1), luck.mean()]
        stats.append(row)
        cov.append(crow)
    stats, cov = np.array(stats), np.array(cov)
    rng = np.random.default_rng(8266101)
    idx = rng.integers(0, len(stats), (a.boot, len(stats)))
    out = {"roots": len(stats), "playouts": sum(len(p) for _, p in roots), "broken": broken, "errors": errors, "skipped": skipped,
           "turns_per_playout": float(np.mean([len(p["luck"]) for _, ps in roots for p in ps])),
           "raw_sd_points": 100 * stats[:, 0].mean() ** .5, "arms": {}}
    for j, (name, k) in enumerate(arms, 1):
        ratio = stats[:, 0].mean() / stats[:, j].mean()
        b = stats[idx, 0].mean(1) / stats[idx, j].mean(1)
        c, v, m = cov[:, 3 * (j - 1)], cov[:, 3 * (j - 1) + 1], cov[:, 3 * (j - 1) + 2]
        mb = 100 * m[idx].mean(1)
        out["arms"][f"{name}, {k} universes"] = {
            "variance_ratio": [round(ratio, 3), np.percentile(b, [2.5, 97.5]).round(3).tolist()],
            "sd_points": round(100 * stats[:, j].mean() ** .5, 2),
            "best_coefficient": round(c.mean() / v.mean(), 3),
            "ratio_at_best_coefficient": round(stats[:, 0].mean() / (stats[:, 0].mean() - c.mean() ** 2 / v.mean()), 3),
            "mean_luck_points": [round(100 * m.mean(), 3), np.percentile(mb, [2.5, 97.5]).round(3).tolist()]}
    main_arm = out["arms"][f"both seats, {K} universes"]["variance_ratio"]
    void = broken > .02 * (out["playouts"] + broken)
    out["decision"] = "VOID" if void else "GO" if main_arm[0] >= 3 and main_arm[1][0] >= 2.5 else "STOP" if main_arm[1][1] < 2 else "PARTIAL"
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
