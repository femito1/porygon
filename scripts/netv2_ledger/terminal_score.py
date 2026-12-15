"""terminal_score.py DIR SHARDS SEED [WEIGHTS_OUT] : scores terminal.py's shards DIR/done/K.jsonl by the rules of scripts/netv2_terminal/PREREG.md.
Pilot shards hold the truth of every move; confirmation shards (--picks) only that of the differing picks."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

TAU, RIDGE, RATE = 0.01, 1e-3, 0.15
folder, shards, seed = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
roots, games, decisions, info, void, why = [], {}, 0, Counter(), Counter(), Counter()
for k in range(shards):
    f = folder / "done" / f"{k}.jsonl"
    if not f.exists():
        continue
    r = [json.loads(x) for x in f.open()]
    want = {"seed": seed + k, "games": 25, "worlds": 128, "truth": 128, "rate": RATE, "min_prob": 0.01, "temperature": 0.5}
    assert all(r[0][c] == str(v) for c, v in want.items()) and r[0]["sha"].startswith("363404a1"), f
    if r[-1]["kind"] != "end" or r[-1]["errors"] or len({x["id"] for x in r if x["kind"] == "game"}) != 25:
        print("not counted:", f)
        continue
    H, confirm = r[0]["horizons"], r[0]["picks"] != "None"
    info["shards"] += 1
    void.update(r[-1]["void"])
    for c in ("why", "why_true"):
        why.update({f"{c[4:]} {w}".strip(): n for w, n in r[-1][c].items()})
    decisions += r[-1]["decisions"]
    for x in r:
        if x["kind"] == "game":
            games[k, x["id"]] = len(games)
        elif x["kind"] == "root":
            for part in ("ends", "true_ends"):
                for ended, refused in (x[part] or {}).values():
                    info["playouts"] += 128
                    info["cut off"] += 128 - ended
                    info["refused first choices"] += refused
            moves = list(x["prior"])
            roots.append({"game": (k, x["id"]), "fold": k % 10, "p": np.array([x["prior"][m] for m in moves]), "picks": x.get("picks"),
                          "q": np.array([np.mean(x["q"][m], 0) if not confirm else x["q"][m] for m in moves]),
                          "q64": None if confirm else np.array([np.mean(x["q"][m][:64], 0) for m in moves]),
                          "t": {m: np.array(t) / 2 for m, t in (x["truth"] or {}).items()}, "moves": moves})
n = len(games)
at = np.array([games[r["game"]] for r in roots])
print(f"{info['shards']} of {shards} shards, {n} games, {len(roots)} roots, void {dict(void)}, {decisions / n:.1f} searched decisions per game; "
      f"{info['playouts']} playouts, {info['cut off']} cut off or failed, {info['refused first choices']} refused first choices\n{dict(why.most_common(8))}")


def resample(total):
    g = np.random.default_rng(0)  # the same games for every comparison
    return np.concatenate([g.multinomial(n, np.full(n, 1 / n), size=500) @ total / n for _ in range(20)])


def show(name, d, changed=None):
    """d: gain at each root. Points per game, with a 95% interval over games."""
    total = 100 * np.bincount(at, weights=d, minlength=n) / RATE
    lo, hi = np.quantile(resample(total), [.025, .975])
    print(f"{name:20s} {total.mean():+6.2f} [{lo:+6.2f}, {hi:+6.2f}] points per game, standard error {total.std(ddof=1) / n ** .5:.2f} (one game: {total.std(ddof=1):.1f})"
          + ("" if changed is None else f"; other move at {100 * changed.mean():4.1f}% of roots, worth {100 * d[changed].mean() if changed.any() else 0:+.2f} each"))
    return total.mean(), lo, hi, total.std(ddof=1)


assert void["truth"] <= .01 * len(roots), "too many roots without truth to count them as no gain"
if confirm:
    assert all(len(r["picks"]) == 2 for r in roots)
    for m in [m for m in roots[0]["picks"] if m != "BASE"]:
        pair = [(str(r["picks"][m]), str(r["picks"]["BASE"])) for r in roots]
        d = np.array([r["t"][a].mean() - r["t"][b].mean() if a != b else 0. for r, (a, b) in zip(roots, pair, strict=True)])
        _, lo, hi, _ = show(f"{m} - BASE", d, np.array([a != b for a, b in pair]))
        print("   ", ("GO to real games" if lo > 0 else "CLOSED" if hi < 1 else "OPEN") if info["shards"] >= .98 * shards else "NO VERDICT (98% of the shards needed)")
    sys.exit()

truth = [np.array([r["t"][m].mean() for m in r["moves"]]) for r in roots]
pick = lambda r, est: int(np.argmax(est + TAU * np.log(r["p"])))  # noqa: E731
picks = {"BASE": [pick(r, r["q"][:, 0]) for r in roots], "BASE64": [pick(r, r["q64"][:, 0]) for r in roots], "END64": [pick(r, r["q64"][:, -1]) for r in roots]}
for j, h in enumerate(H[1:], 1):
    picks["END" if h == "end" else f"H{h}"] = [pick(r, r["q"][:, j]) for r in roots]
use = [H.index(h) for h in (1, 2, 4, 8, "end")]
XX, Xy = np.zeros((10, len(use), len(use))), np.zeros((10, len(use)))
for r, y in zip(roots, truth, strict=True):
    x = r["q"][:, use]
    x, y = x - x.mean(0), y - y.mean()
    XX[r["fold"]] += x.T @ x
    Xy[r["fold"]] += x.T @ y
fit = lambda A, b: np.linalg.solve(A + RIDGE * len(roots) * np.eye(len(use)), b)  # noqa: E731
w = [fit(XX.sum(0) - XX[f], Xy.sum(0) - Xy[f]) for f in range(10)]
picks["BLEND"] = [pick(r, r["q"][:, use] @ w[r["fold"]]) for r in roots]
full = fit(XX.sum(0), Xy.sum(0))
print("BLEND weights for turns 1, 2, 4, 8, end:", full.round(3).tolist())

value = {m: np.array([t[i] for t, i in zip(truth, p, strict=True)]) for m, p in picks.items()}
result = {m: show(f"{m} - BASE", value[m] - value["BASE"], np.array(picks[m]) != picks["BASE"]) for m in picks if m != "BASE"}
show("BASE - raw policy", value["BASE"] - np.array([(r["p"] / r["p"].sum()) @ t for r, t in zip(roots, truth, strict=True)]))
half = [np.array([[r["t"][m][s::2].mean() for m in r["moves"]] for s in (0, 1)]) for r in roots]
show("headroom - BASE", np.array([(b[a.argmax()] + a[b.argmax()]) / 2 for a, b in half]) - value["BASE"])
print(f"the move does not matter (identical truth): {100 * np.mean([len({tuple(t) for t in r['t'].values()}) == 1 for r in roots]):.1f}% of roots")
best = max((m for m in result if m not in ("BASE64", "END64")), key=lambda m: result[m][0])
need = int(np.ceil(result[best][3] ** 2 / .36 ** 2 / 25))
print(f"highest estimate: {best}. Shards of 25 games for a standard error of 0.36: {need}" + ("" if need <= 1600 else f"; at the limit of 1600 it is {result[best][3] / 200:.2f}"))
if info["shards"] < shards:
    sys.exit("the pilot is not complete: no method is named")
if len(sys.argv) > 4:
    unit = lambda j: [float(i == j) for i in range(len(H))]  # noqa: E731
    col = {"END": len(H) - 1, **{f"H{h}": j for j, h in enumerate(H) if h != "end"}}
    blend = [float(full[use.index(j)]) if j in use else 0. for j in range(len(H))]
    Path(sys.argv[4]).write_text(json.dumps({"BASE": unit(0), best: blend if best == "BLEND" else unit(col[best])}))
