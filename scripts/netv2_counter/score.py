"""score.py FOLDER 1|2 : the look after stage 1, or the final rule (PREREG.md). Prints no result before every shard of the stage is there; the look reads nothing of stage 2. The first word is the decision."""
import hashlib
import math
import statistics as st
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "netv2_ledger"))
from deep_score import check, pairs, rows  # noqa: E402

FOES, SIZE, SHARDS = ("P3", "G"), 10, {1: 160, 2: 400}


def estimate(d):
    """d: {opponent: [paired difference]} -> difference in points (equal weight for the opponents) and its standard error, as in netv2_twin"""
    return 100 * st.mean(st.mean(d[f]) for f in FOES), 100 * math.sqrt(sum(st.variance(d[f]) / len(d[f]) for f in FOES)) / len(FOES)


def decide(d, stage):
    m, se = estimate(d)
    gained = sum(sum(d[f]) for f in FOES)  # exact: the scores are quarters; as many pairs against each opponent
    assert len({len(d[f]) for f in FOES}) == 1
    if stage == 1:
        return "CONTINUE" if gained > 0 else "CLOSED FOR BUDGET (says nothing about whether it works)"
    if m - 1.645 * se > 0 and all(200 * sum(d[f]) >= -len(d[f]) for f in FOES):  # no opponent below -0.5 points
        return "ADVANCE"
    return "CLOSED" if m + 1.96 * se < 1 else "UNDECIDED"


def main(folder, stage):
    done, net = folder / "run" / "done", hashlib.sha256((folder / "run" / "net.pt").read_bytes()).hexdigest()
    names = {(a, f, k): f"counter-{a}{f}-{k}" for a in ("", "C") for f in FOES for k in range(SHARDS[stage])}
    missing = [n for n in names.values() if not (done / f"{n}.jsonl.gz").exists()]
    if missing:
        sys.exit(f"NO VERDICT: {len(missing)} of {len(names)} shards missing, {missing[:3]}")
    score, seen = {(a, f): {} for a in ("", "C") for f in FOES}, {a: Counter() for a in ("", "C")}
    for (a, f, k), name in names.items():
        r = rows(str(done / f"{name}.jsonl.gz"))
        check(r, name, net)
        kinds = [x["kind"] for x in r]
        assert kinds.count("config") == kinds.count("end") == 1 and "error" not in kinds and all(x["score"] in (0, .5, 1) for x in r if x["kind"] == "game"), f"{name}: malformed"
        score[a, f] |= {(k, i): s for i, s in pairs(r).items()}
        seen[a].update(kinds)
    keys = [(k, i) for k in range(SHARDS[stage]) for i in range(SIZE)]
    assert all(sorted(x) == keys for x in score.values()), "pairs"
    d = {f: [score["C", f][k] - score["", f][k] for k in keys] for f in FOES}
    m, se = estimate(d)
    print(decide(d, stage))
    print(f"with the option minus without: {m:+.2f} [{m - 1.96 * se:+.2f}, {m + 1.96 * se:+.2f}] (95%, two-sided), SE {se:.3f}, one-sided 95% lower end {m - 1.645 * se:+.2f}; {len(keys)} pairs an arm and opponent; stage {stage}")
    for f in FOES:
        print(f"  {f}: {100 * st.mean(d[f]):+.2f} +-{196 * st.stdev(d[f]) / math.sqrt(len(d[f])):.2f}   with {100 * st.mean(score['C', f].values()):.2f}, without {100 * st.mean(score['', f].values()):.2f}")
    for a in ("", "C"):
        print(f"  records {'with' if a else 'without'}: {dict(seen[a])}")


if __name__ == "__main__":
    if sys.flags.optimize:
        sys.exit("not with -O: it removes the checks")
    main(Path(sys.argv[1]), int(sys.argv[2]))
