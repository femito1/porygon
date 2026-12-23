"""search_score.py DIR : the rule of SEARCH-PREREG.md, once. DIR/{sight,blind,live}/done. Prints no result before every pair is there."""
import hashlib
import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "netv2_ledger"))
from deep_score import check, pairs, rows  # noqa: E402

if sys.flags.optimize:
    sys.exit("not with -O: it removes the checks")
D, ARMS, FOES, SHARDS, SIZE = Path(sys.argv[1]), ("sight", "blind", "live"), ("P3", "G"), 375, 8
NET = {"sight": "7969697382c42b9d", "blind": "ec449be5143e27a0", "live": "363404a17d7a2527"}


def both(x):
    """Equal weight for the two opponents: mean and 95% half-width."""
    return 100 * st.mean(st.mean(x[f]) for f in FOES), 196 * math.sqrt(sum(st.variance(x[f]) / len(x[f]) for f in FOES)) / len(FOES)


missing = [f"{a}/{f}-{k}" for a in ARMS for f in FOES for k in range(SHARDS) if not (D / a / "done" / f"sightsearch-{f}-{k}.jsonl.gz").exists()]
if missing:
    sys.exit(f"NO VERDICT: {len(missing)} of {len(ARMS) * len(FOES) * SHARDS} shards missing, {missing[:3]}")
score, games = {}, {}
for a in ARMS:
    net = hashlib.sha256((D / a / "net.pt").read_bytes()).hexdigest()
    assert net.startswith(NET[a]), f"{a}: another network"
    for f in FOES:
        got, n = {}, [0, 0, 0, 0]
        for k in range(SHARDS):
            name = f"sightsearch-{f}-{k}"
            r = rows(str(D / a / "done" / f"{name}.jsonl.gz"))
            check(r, name, net)
            kinds = [x["kind"] for x in r]
            assert kinds.count("config") == kinds.count("end") == 1 and "error" not in kinds and all(x["score"] in (0, .5, 1) for x in r if x["kind"] == "game"), f"{a}/{name}: malformed"
            got |= {(k, i): s for i, s in pairs(r).items()}
            for x in r:
                if x["kind"] == "game":
                    n = [n[0] + 1, n[1] + x["searched"], n[2] + x["changed"], n[3]]
                elif x["kind"] == "end":
                    n[3] += x["void_roots"]
        assert set(got) == {(k, i) for k in range(SHARDS) for i in range(SIZE)}, f"{a}/{f}: pairs"
        score[a, f], games[a, f] = got, n
keys = sorted(score["sight", "P3"])
print(f"{len(keys)} pairs an arm and opponent, all complete")
for a in ARMS:
    x = {f: [score[a, f][k] for k in keys] for f in FOES}
    print(f"{a:5s} {both(x)[0]:.2f} +-{both(x)[1]:.2f}  ", "  ".join(
        f"{f}: {100 * st.mean(x[f]):.2f}, a game: {games[a, f][1] / games[a, f][0]:.1f} searched, {games[a, f][2] / games[a, f][0]:.1f} changed, {games[a, f][3] / games[a, f][0]:.2f} lost" for f in FOES))
passed = True
for b, yes in (("live", "BETTER THAN LIVE"), ("blind", "SIGHT ITSELF HELPS THE SEARCH")):
    d = {f: [score["sight", f][k] - score[b, f][k] for k in keys] for f in FOES}
    m, h = both(d)
    verdict = (yes if m - h > 0 else f"NOT {yes}" if m + h < 1 else "OPEN") if passed else "no verdict (question 1 was not a yes)"
    print(f"sight minus {b}: {m:+.2f} [{m - h:+.2f}, {m + h:+.2f}] (95%)  ", "  ".join(f"{f}: {100 * st.mean(d[f]):+.2f} +-{196 * st.stdev(d[f]) / math.sqrt(len(d[f])):.2f}" for f in FOES), "  ->", verdict)
    passed = m - h > 0
