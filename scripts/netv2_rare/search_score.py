"""search_score.py DIR [closed] : the rule of SEARCH-PREREG.md. DIR/{rare,blind,live}/done. Prints no result before every pair is there; with `closed` (the matches have ended for good)
98% of the pairs, complete in all three arms, are enough against each opponent."""
import hashlib
import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "netv2_ledger"))
from deep_score import check, pairs, rows  # noqa: E402

if sys.flags.optimize:
    sys.exit("not with -O: it removes the checks")
CLOSED = sys.argv[2:] == ["closed"]
D, ARMS, FOES, SHARDS, SIZE = Path(sys.argv[1]), ("rare", "blind", "live"), ("P3", "J"), 250, 8
NET = {"rare": "00adba5e66902003", "blind": "c77985ba1078bfd6", "live": "363404a17d7a2527"}


def half(x, z):
    return z * st.stdev(x) / math.sqrt(len(x))


def both(x, z):
    """Equal weight for the two opponents: mean and half-width."""
    return 100 * st.mean(st.mean(x[f]) for f in FOES), 100 * math.sqrt(sum(half(x[f], z) ** 2 for f in FOES)) / len(FOES)


score, games = {}, {}
for a in ARMS:
    net = hashlib.sha256((D / a / "net.pt").read_bytes()).hexdigest()
    assert net.startswith(NET[a]), f"{a}: another network"
    for f in FOES:
        got, n = {}, [0, 0, 0, 0]
        for k in range(SHARDS):
            p = D / a / "done" / f"raresearch-{f}-{k}.jsonl.gz"
            if p.exists():
                r = rows(str(p))
                check(r, f"raresearch-{f}-{k}", net)
                kinds = [x["kind"] for x in r]
                assert kinds.count("config") == kinds.count("end") == 1 and "error" not in kinds and all(x["score"] in (0, .5, 1) for x in r if x["kind"] == "game"), f"{p}: malformed"
                got |= {(k, i): s for i, s in pairs(r).items()}
                for x in r:
                    if x["kind"] == "game":
                        n = [n[0] + 1, n[1] + x["searched"], n[2] + x["changed"], n[3]]
                    elif x["kind"] == "end":
                        n[3] += x["void_roots"]
        score[a, f], games[a, f] = got, n
common = {f: sorted(set.intersection(*(set(score[a, f]) for a in ARMS))) for f in FOES}
print("complete pairs:", {f: f"{len(common[f])} of {SHARDS * SIZE}" for f in FOES})
if min(map(len, common.values())) < (.98 if CLOSED else 1) * SHARDS * SIZE:
    sys.exit("NO VERDICT: every pair is needed, or 98% against each opponent once the matches have ended for good")
for a in ARMS:
    x = {f: [score[a, f][k] for k in common[f]] for f in FOES}
    print(f"{a:5s} {both(x, 1.96)[0]:.2f} +-{both(x, 1.96)[1]:.2f}  ", "  ".join(
        f"{f}: {100 * st.mean(x[f]):.2f}, a game: {games[a, f][1] / games[a, f][0]:.1f} searched, {games[a, f][2] / games[a, f][0]:.1f} changed, {games[a, f][3] / games[a, f][0]:.2f} lost" for f in FOES))
for b, yes in (("blind", "CARRIES"), ("live", "BETTER THAN LIVE")):
    d = {f: [score["rare", f][k] - score[b, f][k] for k in common[f]] for f in FOES}
    m, h = both(d, 2.2414)
    print(f"rare minus {b}: {m:+.2f} [{m - h:+.2f}, {m + h:+.2f}] (97.5%)  ", "  ".join(f"{f}: {100 * st.mean(d[f]):+.2f} +-{100 * half(d[f], 1.96):.2f} (95%)" for f in FOES),
          "  ->", yes if m - h > 0 else f"NOT {yes}" if m + h < 1 else "OPEN")
    if any(len(common[f]) < SHARDS * SIZE for f in FOES):
        ends = [100 * st.mean((sum(d[f]) + side * (SHARDS * SIZE - len(d[f]))) / (SHARDS * SIZE) for f in FOES) for side in (-1, 1)]
        print(f"   if every missing pair had gone fully to {b}: {ends[0]:+.2f}; fully to rare: {ends[1]:+.2f}")
