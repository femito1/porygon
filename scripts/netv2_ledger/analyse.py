"""Variance components of the one-turn value change, and what each advantage estimator could remove."""
import argparse
import json

import numpy as np

LAM = 0.754


def components(root, shape):
    """Unbiased two-way random-effects estimates: my move, their move, interaction, dice, and squared offset."""
    A, B, K = shape
    x = np.array(root["child"], float).reshape(shape)
    cell, gm = x.mean(2), x.mean()
    ra, rb = cell.mean(1), cell.mean(0)
    ms_d = ((x - cell[..., None]) ** 2).sum() / (A * B * (K - 1))
    ms_ab = K * ((cell - ra[:, None] - rb[None] + gm) ** 2).sum() / ((A - 1) * (B - 1))
    ms_a = B * K * ((ra - gm) ** 2).sum() / (A - 1)
    ms_b = A * K * ((rb - gm) ** 2).sum() / (B - 1)
    d, ab = ms_d, (ms_ab - ms_d) / K
    a, b = (ms_a - ms_ab) / (B * K), (ms_b - ms_ab) / (A * K)
    off = (gm - root["value"]) ** 2 - (a / A + b / B + ab / (A * B) + d / (A * B * K))
    return np.array([a, b, ab, d, off])


def summary(c, lam=LAM):
    a, b, ab, d, off = c
    tail = 1 / (1 - lam ** 2)
    total = (a + b + ab + d + off) * tail
    return {
        "one_turn_sd_points": 100 * max(a + b + ab + d + off, 0) ** .5,
        "share_mine": a / (a + b + ab + d + off), "share_theirs": b / (a + b + ab + d + off),
        "share_interaction": ab / (a + b + ab + d + off), "share_dice": d / (a + b + ab + d + off),
        "share_offset": off / (a + b + ab + d + off),
        "signal_share_of_gae": a / total,
        "gain_perfect_joint_q": total / (a + d * tail),
        "gain_joint_q_4_rerolls": total / (a + d * tail / 4),
        "gain_rerolls_only_4": total / ((a + b + ab + d + off) * tail - d * tail * 3 / 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--boot", type=int, default=4000)
    args = ap.parse_args()
    rows, games, turns, n_bad, errors, cfg = [], [], [], 0, 0, None
    for f in args.files:
        for line in open(f):
            r = json.loads(line)
            if r["kind"] == "config":
                cfg = tuple(int(r[k]) for k in ("own", "foe", "dice"))
            elif r["kind"] == "error":
                errors += 1
            elif r["kind"] == "root":
                if None in r["child"]:
                    n_bad += 1
                    continue
                rows.append(components(r, cfg))
                games.append((f, r["root"].split("r")[0]))
                turns.append(r["turn"])
    forks = len(rows) * int(np.prod(cfg))
    void = n_bad > .02 * (len(rows) + n_bad) or errors > .005 * forks
    rows, turns = np.array(rows), np.array(turns)
    names = sorted(set(games))
    index = {g: i for i, g in enumerate(names)}
    gi = np.array([index[g] for g in games])
    sums = np.zeros((len(names), 5))
    np.add.at(sums, gi, rows)
    point = summary(rows.mean(0))
    rng = np.random.default_rng(8266001)
    boots = []
    for _ in range(args.boot):
        w = np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names))
        boots.append(summary(w @ sums))  # every reported quantity but the sd is a ratio
    ci = {k: np.percentile([b[k] for b in boots], [2.5, 97.5]).round(4).tolist() for k in point}
    n = np.bincount(gi, minlength=len(names))
    sd = [100 * max((w @ sums).sum() / (w @ n), 0) ** .5 for w in
          (np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)) for _ in range(args.boot))]
    ci["one_turn_sd_points"] = np.percentile(sd, [2.5, 97.5]).round(3).tolist()
    out = {"roots": len(rows), "games": len(names), "incomplete_roots": n_bad, "errors": errors,
           "components": dict(zip(("mine", "theirs", "interaction", "dice", "offset"), rows.mean(0).round(6).tolist())),
           "estimates": {k: [round(float(v), 4), ci[k]] for k, v in point.items()},
           "by_turn": {f"{lo}-{hi}": {"roots": int(m.sum()), **{k: round(float(v), 3) for k, v in summary(rows[m].mean(0)).items()}}
                       for lo, hi in ((1, 5), (6, 12), (13, 20), (21, 999)) if (m := (turns >= lo) & (turns <= hi)).sum() > 20}}
    lo, hi = ci["gain_perfect_joint_q"]
    out["decision"] = ("VOID" if void else "BUILD" if point["gain_perfect_joint_q"] >= 2 and lo >= 1.5 else "KILL" if hi < 1.5 else "WEAK")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
