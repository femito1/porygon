"""python fp_replay.py JOB_DIR JOB_DIR ... : FREE minus MIX against Foul Play (FREE-PREREG.md). Each JOB_DIR holds free/ and mix/ (one foulplay-* run each), played on one machine with the
same teams. Every run must pass fp_audit.py against the other arm of its job; then the pairs of all jobs are pooled. A tie counts one half."""
import math
import sys
from pathlib import Path

if __package__:
    from .fp_audit import facts, faults, rows
else:
    from fp_audit import facts, faults, rows


def pair_scores(run):
    out = {}
    for b in rows(Path(run) / "battles.jsonl"):
        out.setdefault(b["pair"], []).append(.5 if not b["winner"] else float(b["winner"].startswith("hon")))
    return {p: sum(g) / len(g) for p, g in out.items()}


def mean_ci(x):
    m = sum(x) / len(x)
    return m, 1.96 * math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1) / len(x))


def runs_of(job):
    runs = {}
    for arm in ("free", "mix"):
        found = sorted((Path(job) / arm).glob("foulplay-*"))
        if len(found) != 1:
            raise SystemExit(f"{job}/{arm}: {len(found)} runs, one expected")
        runs[arm] = found[0]
    return runs


def audit(job):
    f = {arm: facts(run) for arm, run in runs_of(job).items()}
    return f, {arm: faults(f[arm], f[other]) for arm, other in (("free", "mix"), ("mix", "free"))}


def main(jobs):
    fit, arms, gain = True, {"free": [], "mix": []}, []
    for job in jobs:
        f, bad = audit(job)
        for arm in ("free", "mix"):
            n = max(f[arm]["decisions"], 1)
            print(f"{job} {arm}: {f[arm]['games']} games; of {n} decisions {f[arm]['cut_short'] / n:.2%} cut short, {f[arm]['killed'] / n:.2%} killed, {f[arm]['crashes']} crashed, "
                  f"{f[arm]['no_clock'] / n:.2%} without the clock; off the board: ours {f[arm]['ours_off_board']}, all {f[arm]['off_board']}; {'fit' if not bad[arm] else 'NOT FIT: ' + ', '.join(bad[arm])}")
            fit &= not bad[arm]
        if any(bad.values()):
            continue
        s = {arm: pair_scores(run) for arm, run in runs_of(job).items()}
        for arm in arms:
            arms[arm] += [s[arm][p] for p in sorted(s[arm])]
        here = [s["free"][p] - s["mix"][p] for p in sorted(s["free"])]
        gain += here
        print(f"{job}: FREE minus MIX {100 * sum(here) / len(here):+.2f} over {len(here)} pairs")
    if not fit:
        print("NOT FIT: no score")
        return 1
    for arm, x in arms.items():
        print("{}: {:.2f} +- {:.2f}".format(arm, *(100 * v for v in mean_ci(x))))
    m, h = mean_ci(gain)
    print(f"FREE minus MIX: {100 * m:+.2f} [{100 * (m - h):+.2f}, {100 * (m + h):+.2f}] over {len(gain)} pairs")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
