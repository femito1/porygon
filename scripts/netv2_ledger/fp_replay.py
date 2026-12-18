"""FREE minus MIX against Foul Play (FREE-PREREG.md).
    python fp_replay.py RUNS SHA256           RUNS holds the two registered jobs, one/ and two/, each with free/ and mix/; SHA256 is the committed hash of REGISTRATION.sha256: the score
    python fp_replay.py --audit JOB GAMES     the faults of one job's arms, no result
Both jobs must have ended with COMPLETE (fp_replay_run.sh writes it after the pilots, the games, the comparison of the files with the registered list and the audit), with the registered
settings word for word, the committed list of files before and after the games, and no pair of teams in common. Nothing about a result is printed unless every arm of both jobs passes fp_audit.py against the other arm of its job and is what was registered. A tie counts one half."""
import hashlib
import math
import re
import sys
from pathlib import Path

if __package__:
    from .fp_audit import facts, faults
else:
    from fp_audit import facts, faults

JOBS, GAMES = {"one": (8274960, ("free", "mix")), "two": (8274970, ("mix", "free"))}, 504  # as in fp_replay_run.sh
CUT = {"free": "0.0", "mix": "0.01"}  # min_prob and tau
ARGS = ('args: {0}/net.pt {1} --gen 9 --seed {2} --k 12 --fp-iters 200000 --temperature 0.5 --device cuda --deep {{"weights": [' + ", ".join(["0.125"] * 8)
        + '], "worlds": 64, "chunk": 64, "seconds": 30, "device": "cuda", "first": 1.0, "later": 1.0, "other": "{0}/P4.pt", "min_prob": {3}, "tau": {3}}} (K=12 x 42 games, ')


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
        print(f"{job} {arm}: {a['games']} games; of {n} decisions {a['cut_short'] / n:.2%} cut short, {a['killed'] / n:.2%} killed, {a['skipped'] / n:.2%} skipped, {a['fallbacks'] / n:.2%} the network's own for want of worlds, {a['crashes']} crashed, "
              f"Foul Play started again {a['foe_restarts']} times, {a['no_clock'] / n:.2%} without the clock; off the board: ours {a['ours_off_board']}, theirs {a['theirs_off_board']}; {'fit' if not bad[arm] else 'NOT FIT: ' + ', '.join(bad[arm])}")
    return f, bad


def other_design(job, seed, order, sha):
    """What the job's status, its two lists of files, the arms' manifests and the folder dates say against the registration."""
    runs, status, folder = runs_of(job), Path(job) / "STATUS", Path(job).resolve().parent.parent
    bad = [] if status.exists() and status.read_text().splitlines()[-1].endswith("Z COMPLETE") else ["the job did not end with COMPLETE"]
    for moment in ("start", "end"):
        made = Path(job) / f"{moment}.sha256"
        if not made.exists() or hashlib.sha256(made.read_bytes()).hexdigest() != sha:
            bad.append(f"not the registered files at the {moment}")
    for arm, run in runs.items():
        if not any(line.startswith(ARGS.format(folder, GAMES, seed, CUT[arm])) for line in (run / "manifest.txt").read_text().splitlines()):
            bad.append(f"{arm}: other settings")
    when = {arm: re.search(r"\d{8}-\d{6}", run.name)[0] for arm, run in runs.items()}
    return bad + ([] if when[order[0]] < when[order[1]] else ["arms in the other order"])


def main(runs, sha):
    jobs, fit, teams = {name: Path(runs) / name for name in JOBS}, True, []
    record = {}
    for name, job in jobs.items():
        f, bad = audit(job, GAMES)
        wrong = other_design(job, *JOBS[name], sha)
        if wrong:
            print(f"{job}: not the registered job: {', '.join(wrong)}")
        fit &= not wrong and not any(bad.values())
        teams.append({frozenset(t) for t in f["free"]["teams"].values()})
        record[name] = {arm: f[arm]["scores"] for arm in f}
    if teams[0] & teams[1]:
        print(f"{len(teams[0] & teams[1])} pairs of teams in both jobs")
        fit = False
    if not fit:
        print("NOT FIT: no score")
        return 1
    arms, gain = {"free": [], "mix": []}, []
    for name, s in record.items():  # what was audited, not read again
        for arm in arms:
            arms[arm] += [s[arm][p] for p in sorted(s[arm])]
        here = [s["free"][p] - s["mix"][p] for p in sorted(s["free"])]
        gain += here
        print(f"job {name}: FREE minus MIX {100 * sum(here) / len(here):+.2f} over {len(here)} pairs")
    for arm, x in arms.items():
        print("{}: {:.2f} +- {:.2f}".format(arm, *(100 * v for v in mean_ci(x))))
    m, h = mean_ci(gain)
    print(f"FREE minus MIX: {100 * m:+.2f} [{100 * (m - h):+.2f}, {100 * (m + h):+.2f}] over {len(gain)} pairs")
    return 0


if __name__ == "__main__":
    if sys.argv[1] == "--audit":
        sys.exit(any(audit(sys.argv[2], int(sys.argv[3]))[1].values()))
    sys.exit(main(*sys.argv[1:]))
