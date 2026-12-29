"""score.py CHALLENGER INCUMBENT [PREFIX] : the rule of PREREG.md, once, when every shard of both folders is there. PREFIX: the challenger's arms where its search differs (H: six turns, W: the Tera inputs).
The first word is the decision. A folder: net.pt, done/main7085-ARM-K.jsonl.gz."""
import hashlib
import math
import statistics as st
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "netv2_ledger"))
from deep_score import check, pairs, rows  # noqa: E402

FOES, SIZE, SHARDS = ("P3", "G"), 8, 375


def estimate(d):
    """d: {opponent: [paired difference]} -> difference in points (equal weight for the opponents) and its standard error, as in netv2_twin"""
    return 100 * st.mean(st.mean(d[f]) for f in FOES), 100 * math.sqrt(sum(st.variance(d[f]) / len(d[f]) for f in FOES)) / len(FOES)


def decide(d):
    m, se = estimate(d)
    return "ADVANCE" if m - 1.96 * se > 0 and all(200 * sum(d[f]) >= -len(d[f]) for f in FOES) else "RETAIN"  # no opponent below -0.5 points


def read(folder, prefix=""):
    names = {(f, k): f"main7085-{prefix}{f}-{k}" for f in FOES for k in range(SHARDS)}
    missing = [n for n in names.values() if not (folder / "done" / f"{n}.jsonl.gz").exists()]
    if missing:
        sys.exit(f"NO VERDICT: {folder.name}: {len(missing)} of {len(names)} shards missing, {missing[:3]}")
    return names


def scores(folder, names):
    net, out, seen = hashlib.sha256((folder / "net.pt").read_bytes()).hexdigest(), {f: {} for f in FOES}, Counter()
    for (f, k), name in names.items():
        r = rows(str(folder / "done" / f"{name}.jsonl.gz"))
        check(r, name, net)
        kinds = [x["kind"] for x in r]
        assert kinds.count("config") == kinds.count("end") == 1 and "error" not in kinds and all(x["score"] in (0, .5, 1) for x in r if x["kind"] == "game"), f"{name}: malformed"
        out[f] |= {(k, i): s for i, s in pairs(r).items()}
        seen.update(kinds)
    keys = [(k, i) for k in range(SHARDS) for i in range(SIZE)]
    assert all(sorted(x) == keys for x in out.values()), "pairs"
    return out, seen, net


def main(challenger, incumbent, prefix=""):
    a, b = read(challenger, prefix), read(incumbent)  # both whole before either is opened
    (new, seen_a, net_a), (old, seen_b, net_b) = scores(challenger, a), scores(incumbent, b)
    d = {f: [new[f][k] - old[f][k] for k in sorted(new[f])] for f in FOES}
    m, se = estimate(d)
    print(decide(d))
    print(f"challenger minus incumbent: {m:+.2f} [{m - 1.96 * se:+.2f}, {m + 1.96 * se:+.2f}] (95%, two-sided), SE {se:.3f}; {len(d['P3'])} pairs a network and opponent; {net_a[:16]} against {net_b[:16]}")
    for f in FOES:
        print(f"  {f}: {100 * st.mean(d[f]):+.2f} +-{196 * st.stdev(d[f]) / math.sqrt(len(d[f])):.2f}   challenger {100 * st.mean(new[f].values()):.2f}, incumbent {100 * st.mean(old[f].values()):.2f}")
    print(f"  records of the challenger {dict(seen_a)}\n  records of the incumbent {dict(seen_b)}")


if __name__ == "__main__":
    if sys.flags.optimize:
        sys.exit("not with -O: it removes the checks")
    main(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:4])
