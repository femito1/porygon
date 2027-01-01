"""match_score.py FOLDER 1|2 : the look after stage 1, or the final rule of MATCH-PREREG.md (the numbers are netv2_counter/score.py's). Prints no result before every shard of the stage is there; the look reads nothing of stage 2.
The first word is the decision."""
import hashlib
import math
import statistics as st
import sys
from collections import Counter
from pathlib import Path

sys.path[:0] = [str(Path(__file__).parents[2]), str(Path(__file__).parents[1] / "netv2_ledger")]
from deep_score import check, pairs, rows  # noqa: E402
from scripts.netv2_counter.score import FOES, SHARDS, SIZE, decide, estimate  # noqa: E402

OPTION = {"": "False", "E": "True"}  # what each arm was played with


def main(folder, stage, shards=SHARDS):
    done, net = folder / "run" / "done", hashlib.sha256((folder / "run" / "net.pt").read_bytes()).hexdigest()
    names = {(a, f, k): f"deduce-{a}{f}-{k}" for a in OPTION for f in FOES for k in range(shards[stage])}
    missing = [n for n in names.values() if not (done / f"{n}.jsonl.gz").exists()]
    if missing:
        sys.exit(f"NO VERDICT: {len(missing)} of {len(names)} shards missing, {missing[:3]}")
    score, seen, same = {(a, f): {} for a in OPTION for f in FOES}, {a: Counter() for a in OPTION}, 0
    for (a, f, k), name in names.items():
        r = rows(str(done / f"{name}.jsonl.gz"))
        check(r, name, net)
        kinds = [x["kind"] for x in r]
        assert kinds.count("config") == kinds.count("end") == 1 and "error" not in kinds and all(x["score"] in (0, .5, 1) for x in r if x["kind"] == "game"), f"{name}: malformed"
        assert r[0].get("deduce") == OPTION[a], f"{name}: {'without' if a else 'with'} the option"
        score[a, f] |= {(k, i): s for i, s in pairs(r).items()}
        seen[a].update(kinds)
    keys = [(k, i) for k in range(shards[stage]) for i in range(SIZE)]
    assert all(sorted(x) == keys for x in score.values()), "pairs"
    d = {f: [score["E", f][k] - score["", f][k] for k in keys] for f in FOES}
    same = sum(x == 0 for f in FOES for x in d[f])
    assert same < len(FOES) * len(keys), "both arms are the same player: nothing is compared"
    m, se = estimate(d)
    print(decide(d, stage))
    print(f"with the option minus without: {m:+.2f} [{m - 1.96 * se:+.2f}, {m + 1.96 * se:+.2f}] (95%, two-sided), SE {se:.3f}, one-sided 95% lower end {m - 1.645 * se:+.2f}; {len(keys)} pairs an arm and opponent; stage {stage}")
    for f in FOES:
        print(f"  {f}: {100 * st.mean(d[f]):+.2f} +-{196 * st.stdev(d[f]) / math.sqrt(len(d[f])):.2f}   with {100 * st.mean(score['E', f].values()):.2f}, without {100 * st.mean(score['', f].values()):.2f}")
    print(f"  pairs with the same score in both arms: {same} of {len(FOES) * len(keys)}")
    for a in OPTION:
        print(f"  records {'with' if a else 'without'}: {dict(seen[a])}")


if __name__ == "__main__":
    if sys.flags.optimize:
        sys.exit("not with -O: it removes the checks")
    main(Path(sys.argv[1]), int(sys.argv[2]))
