"""late.py ARENA.jsonl... -- CONTROL.jsonl... : WHERE2.md's measure and rule, from the outputs of values.py and mirror.py (also .gz)."""
import gzip
import json
import math
import statistics as st
import sys


def shortfalls(files):
    """[(turns 1 to 8, turn 9 on)] for every game that was won or lost"""
    out = []
    for f in files:
        with (gzip.open if f.endswith(".gz") else open)(f, "rt") as lines:
            for g in map(json.loads, lines):
                if not g["rows"] or g["won"] not in (0, 1):
                    continue
                v, part = [r["v"] for r in g["rows"]] + [g["won"]], [0., 0.]
                for k, r in enumerate(g["rows"]):
                    part[r["turn"] > 8] += v[k] - v[k + 1]
                out.append(tuple(part))
    return out


def difference(a, b):
    m = 100 * (st.mean(a) - st.mean(b))
    h = 196 * math.sqrt(st.variance(a) / len(a) + st.variance(b) / len(b))
    return m, m - h, m + h


def decide(late):
    return "PERSISTS" if late[1] > 0 and late[0] >= 2 else "GONE"


def main(args):
    cut = args.index("--")
    arena, control = shortfalls(args[:cut]), shortfalls(args[cut + 1:])
    print(decide(difference([x[1] for x in arena], [x[1] for x in control])))
    print(f"{len(arena)} arena games, {len(control)} control games; shortfall in points a game")
    for name, f in (("whole game", sum), ("turns 1 to 8", lambda x: x[0]), ("turn 9 on", lambda x: x[1])):
        a, b = [f(x) for x in arena], [f(x) for x in control]
        print("  {:13s} arena {:+6.2f}  control {:+6.2f}  difference {:+6.2f} [{:+.2f}, {:+.2f}]".format(name, 100 * st.mean(a), 100 * st.mean(b), *difference(a, b)))


if __name__ == "__main__":
    main(sys.argv[1:])
