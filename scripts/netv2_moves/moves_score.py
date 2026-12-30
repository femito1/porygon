"""moves_score.py DIR : the rule of PREREG.md, once, when every shard of both searches is there. The first word is the decision. DIR: net.pt, done/moves-ARM-K.jsonl.gz."""
import hashlib
import math
import statistics as st
import sys
from collections import Counter
from pathlib import Path

for x in ("netv2_ledger", "netv2_main7085"):
    sys.path.insert(0, str(Path(__file__).parents[1] / x))
from deep_score import check, pairs, rows  # noqa: E402
from score import FOES, estimate  # noqa: E402 - the difference in points, equal weight for the opponents, and its standard error

SIZE, SHARDS = 8, 150


def decide(d):
    m, se = estimate(d)
    return "BUILD" if m >= 2 - 1e-9 and m - 1.96 * se > 0 and all(sum(d[f]) > 0 for f in FOES) else "CLOSED"


def main(folder):
    names = {(p, f, k): f"moves-{p}{f}-{k}" for p in ("", "M") for f in FOES for k in range(SHARDS)}
    missing = [n for n in names.values() if not (folder / "done" / f"{n}.jsonl.gz").exists()]
    if missing:
        sys.exit(f"NO VERDICT: {len(missing)} of {len(names)} shards missing, {missing[:3]}")
    net, got, why = hashlib.sha256((folder / "net.pt").read_bytes()).hexdigest(), {(p, f): {} for p in ("", "M") for f in FOES}, Counter()
    for (p, f, k), name in names.items():
        r = rows(str(folder / "done" / f"{name}.jsonl.gz"))
        check(r, name, net)
        kinds = [x["kind"] for x in r]
        assert kinds.count("config") == kinds.count("end") == 1 and "error" not in kinds and all(x["score"] in (0, .5, 1) for x in r if x["kind"] == "game"), f"{name}: malformed"
        got[p, f] |= {(k, i): s for i, s in pairs(r).items()}
        told = {w: n for w, n in r[-1].get("why", {}).items() if w.startswith(("told", "untold"))}
        assert told.get("told: Pokemon", 0) > 0 if p else not told, f"{name}: told {told}"
        why.update(told)
    keys = [(k, i) for k in range(SHARDS) for i in range(SIZE)]
    assert all(sorted(x) == keys for x in got.values()), "pairs"
    d = {f: [got["M", f][k] - got["", f][k] for k in keys] for f in FOES}
    m, se = estimate(d)
    print(decide(d))
    print(f"told the hidden moves minus usual: {m:+.2f} [{m - 1.96 * se:+.2f}, {m + 1.96 * se:+.2f}] (95%, two-sided), SE {se:.3f}; {len(keys)} pairs a search and opponent; network {net[:16]}")
    for f in FOES:
        print(f"  {f}: {100 * st.mean(d[f]):+.2f} +-{196 * st.stdev(d[f]) / math.sqrt(len(d[f])):.2f}   told {100 * st.mean(got['M', f].values()):.2f}, usual {100 * st.mean(got['', f].values()):.2f}")
    n, no = why["told: Pokemon"], sum(v for w, v in why.items() if w.startswith("untold"))
    print(f"  told: {n} Pokemon (counted once a drawn world), {why['told: Pokemon with a hidden move']} of them with a hidden move, {why['told: hidden moves']} hidden moves; not told, drawn as usual: {no} ({100 * no / (n + no):.2f}%)")
    for w, v in sorted(((w, v) for w, v in why.items() if w.startswith("untold")), key=lambda x: -x[1])[:8]:
        print(f"    {v:8d} {w}")


if __name__ == "__main__":
    if sys.flags.optimize:
        sys.exit("not with -O: it removes the checks")
    main(Path(sys.argv[1]))
