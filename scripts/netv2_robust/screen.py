"""Exploratory screen, SCREEN.md. Run with python -m scripts.netv2_robust.screen THIRD_DIR."""
import json
import math
import sys
from collections import Counter
from pathlib import Path

NETS = ["363404a17d7a", "48926a2c88fe", "f0cacfd680b2", "d4cab2e4988a"]
GRID = (0.125, 0.25, 0.5)


def read(path, seed):
    with path.open() as f:
        config, *rows, end = map(json.loads, f)
    assert config["kind"] == "config" and config["sha"] == NETS and int(config["seed"]) == seed, path
    assert (config["games"], config["last_turn"], config["ends"]) == ("125", "30", "32"), path
    assert end["kind"] == "end" and len(rows) + end["count"].get("over first", 0) == 125, path
    assert len({int(r["id"]) for r in rows}) == len(rows) and all(0 <= int(r["id"]) < 125 for r in rows), path
    for r in rows:
        assert r["kind"] in {"same", "split", "void", "error"}, path
        if r["kind"] in {"void", "error"}:
            continue
        assert r["q"].keys() == r["menu"].keys() and str(r["picks"]["M2"]) in r["menu"], path
        assert all(.01 <= p <= 1 for p in r["menu"].values()), path
        assert all(len(v) == 3 and all(x is None or 0 <= x <= 1 for x in v) for v in r["q"].values()), path
        if r["kind"] == "split":
            k = r["k"]
            assert len(set(k)) == len(k) and all(0 <= i < 32 for i in k) and sum(i % 4 != 0 for i in k) >= 16, path
            assert set(r["won"]) == {str(x) for x in r["picks"].values() if x is not None}, path
            assert all(len(v) == len(k) and set(v) <= {0, .5, 1} for v in r["won"].values()), path
    return rows


def pick(menu, q, c):
    f = max(menu, key=menu.get)

    def score(x):
        s, p = q[x][0] - q[f][0], q[x][1] - q[f][1]
        return (s + p) / 2 + .01 * math.log(menu[x]) - c * abs(s - p)

    return max(menu, key=score)


def difference(row, new, old):
    if new == old:
        return 0.
    won = row.get("won", {})
    if new not in won or old not in won:
        return None
    d = [x - y for x, y, k in zip(won[new], won[old], row["k"], strict=True) if k % 4]
    return 100 * sum(d) / len(d)


def estimate(sums, counts):
    n, g = sum(counts), len(counts)
    d = math.fsum(sums) / n
    residual = sum((s - d * m) ** 2 for s, m in zip(sums, counts, strict=True))
    return d, math.sqrt(g / (g - 1) * residual) / n


def half(folder, seeds, grid):
    counts, sums = [], {c: [] for c in grid}
    changes, missing, totals = Counter(), Counter(), Counter()
    for seed in seeds:
        n = 0
        gains = {c: [] for c in grid}
        for r in read(folder / f"{seed}.jsonl", seed):
            totals[r["kind"]] += 1
            if r["kind"] in {"void", "error"} or any(None in v[:2] for v in r["q"].values()):
                continue
            n += 1
            old = pick(r["menu"], r["q"], 0)
            totals["different from M2"] += old != str(r["picks"]["M2"])
            for c in grid:
                new = pick(r["menu"], r["q"], c)
                changes[c] += new != old
                gain = difference(r, new, old)
                if gain is None:
                    missing[c] += 1
                else:
                    gains[c].append(gain)
        counts.append(n)
        for c in grid:
            sums[c].append(math.fsum(gains[c]))

    n = sum(counts)
    searched = totals["same"] + totals["split"] + totals["void"]
    print(f"Seeds {seeds[0]}–{seeds[-1]} (M)   {n}/{searched} eligible   {dict(totals)}")
    scores = {}
    for c in grid:
        d, se = estimate(sums[c], counts)
        lost, changed = missing[c], changes[c]
        lo = d - 1.290 * se
        print(f"c={c}   D {d:+.5f} [{d-1.984*se:+.5f}, {d+1.984*se:+.5f}]   SE {se:.5f}   lower90 {lo:+.5f}")
        print(f"  covered {n-lost}/{n}, changes {changed-lost}/{changed}, covered mean {d*n/(n-lost):+.5f}, "
              f"range [{d-100*lost/n:+.5f}, {d+100*lost/n:+.5f}]")
        scores[c] = d
        if len(grid) == 1:
            go = d >= .05 and lo > 0 and changed > 0 and 2 * lost <= changed and n >= .95 * searched
            print("Prepare fresh confirmation" if go else "Stop")
    return max(grid, key=scores.get)


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run without -O to validate the THIRD files")
    folder = Path(sys.argv[1])
    assert {p.name for p in folder.glob("*.jsonl")} == {f"{i}.jsonl" for i in range(5001, 5201)}
    chosen = half(folder, range(5001, 5101), GRID)
    print(f"Selected c={chosen}", flush=True)
    half(folder, range(5101, 5201), (chosen,))
