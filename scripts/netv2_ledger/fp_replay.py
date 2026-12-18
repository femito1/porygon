"""FREE minus MIX against Foul Play (FREE-PREREG.md).
    python fp_replay.py RUNS                  RUNS holds the two registered jobs, one/ and two/, each with free/ and mix/: the score
    python fp_replay.py --audit JOB GAMES     the faults of one job's arms, no result
Nothing about a result is printed unless every arm of both jobs passes fp_audit.py against the other arm of its job and is what was registered. A tie counts one half."""
import math
import re
import sys
from pathlib import Path

if __package__:
    from .fp_audit import facts, faults, rows
else:
    from fp_audit import facts, faults, rows

JOBS, GAMES = {"one": (8274960, ("free", "mix")), "two": (8274970, ("mix", "free"))}, 504  # as in fp_replay_run.sh
CUT = {"free": '"min_prob": 0.0, "tau": 0.0', "mix": '"min_prob": 0.01, "tau": 0.01'}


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


def audit(job, games):
    f = {arm: facts(run) for arm, run in runs_of(job).items()}
    bad = {arm: faults(f[arm], f[other], games) for arm, other in (("free", "mix"), ("mix", "free"))}
    for arm, a in f.items():
        n = max(a["decisions"], 1)
        print(f"{job} {arm}: {a['games']} games; of {n} decisions {a['cut_short'] / n:.2%} cut short, {a['killed'] / n:.2%} killed, {a['skipped'] / n:.2%} skipped, {a['crashes']} crashed, "
              f"{a['no_clock'] / n:.2%} without the clock; off the board: ours {a['ours_off_board']}, all {a['off_board']}; {'fit' if not bad[arm] else 'NOT FIT: ' + ', '.join(bad[arm])}")
    return f, bad


def other_design(job, seed, order):
    """What the arms' manifests and folder dates say against the registration."""
    runs, bad = runs_of(job), []
    for arm, run in runs.items():
        told = (run / "manifest.txt").read_text()
        bad += [f"{arm}: not {w}" for w in (f"--seed {seed} ", "--fp-iters 200000 ", CUT[arm], '"worlds": 64', '"seconds": 30') if w not in told]
    when = {arm: re.search(r"\d{8}-\d{6}", run.name)[0] for arm, run in runs.items()}
    return bad + ([] if when[order[0]] < when[order[1]] else ["arms in the other order"])


def main(runs):
    jobs, fit, teams = {name: Path(runs) / name for name in JOBS}, True, []
    for name, job in jobs.items():
        f, bad = audit(job, GAMES)
        wrong = other_design(job, *JOBS[name])
        if wrong:
            print(f"{job}: not the registered job: {', '.join(wrong)}")
        fit &= not wrong and not any(bad.values())
        teams.append(f["free"]["teams"])
    if teams[0] == teams[1]:
        print("both jobs played the same teams")
        fit = False
    if not fit:
        print("NOT FIT: no score")
        return 1
    arms, gain = {"free": [], "mix": []}, []
    for job in jobs.values():
        s = {arm: pair_scores(run) for arm, run in runs_of(job).items()}
        for arm in arms:
            arms[arm] += [s[arm][p] for p in sorted(s[arm])]
        here = [s["free"][p] - s["mix"][p] for p in sorted(s["free"])]
        gain += here
        print(f"{job}: FREE minus MIX {100 * sum(here) / len(here):+.2f} over {len(here)} pairs")
    for arm, x in arms.items():
        print("{}: {:.2f} +- {:.2f}".format(arm, *(100 * v for v in mean_ci(x))))
    m, h = mean_ci(gain)
    print(f"FREE minus MIX: {100 * m:+.2f} [{100 * (m - h):+.2f}, {100 * (m + h):+.2f}] over {len(gain)} pairs")
    return 0


if __name__ == "__main__":
    if sys.argv[1] == "--audit":
        sys.exit(any(audit(sys.argv[2], int(sys.argv[3]))[1].values()))
    sys.exit(main(sys.argv[1]))
