"""score.py DIR : new minus live against Foul Play, once (PREREG.md): on to the arena trial if it is at least -2.5, otherwise stop.
score.py --audit RUNS GAMES : the faults of both arms of one part, no result.
score.py --design DIR pilot : is what was played what was registered? Only the pilot (a rehearsal), no result.
A tie counts one half. Nothing is printed about a result unless the runner ended with COMPLETE and both parts pass fp_audit.py, each arm against the other.
Before that, each arm must have been played with its own network, its own search (arms.py), seed and settings (the runs' manifests), in the registered order, with the registered files before and after."""
import hashlib
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arms import LIVE, wrong  # noqa: E402

PARTS = (("pilot", "new", 1, 24), ("one", "new", 0, 504), ("two", "live", 10, 504))  # name, the arm that plays first, seed after the registered one, games
P4 = "48926a2c88fe211a"


def audit(part, games):
    from fp_audit import facts, faults
    f = {}
    for arm in ("new", "live"):
        runs = sorted((part / arm).glob("foulplay-*"))
        if len(runs) != 1:
            sys.exit(f"{part}/{arm}: {len(runs)} runs, one expected")
        f[arm] = facts(runs[0])
    bad = {arm: faults(f[arm], f[other], games) for arm, other in (("new", "live"), ("live", "new"))}
    for arm, a in f.items():
        n = max(a["decisions"], 1)
        print(f"{part.name} {arm}: {a['games']} games, {n} decisions, {a['searched'] / n:.1%} searched, {a['cut_short'] / n:.2%} cut short, {a['killed'] + a['skipped']} without a search, "
              f"{a['fallbacks'] / n:.2%} the network's own for want of worlds, {a['crashes']} crashed; {'fit' if not bad[arm] else 'NOT FIT: ' + ', '.join(bad[arm])}")
    return f, any(bad.values())


def design(d, parts=PARTS):
    """What the manifests, the folder dates and the lists of files say against run.sh and arms.py."""
    d = Path(d)
    status, listed, bad = (d / "STATUS").read_text(), (d / "REGISTRATION.sha256").read_text(), []
    said = re.search(r"prepared, (\w+), seed (\d+), new network (\w{16})", status)
    if not said:
        return ["STATUS does not say which check it is"]
    check, seed, sha = said.groups()
    for name, want in (("net.pt", LIVE), ("P4.pt", P4), ("new.pt", sha), *((f"{a}.json", hashlib.sha256((d / f"{a}.json").read_bytes()).hexdigest()) for a in ("live", "new"))):
        if not re.search(rf"^{want}\w* +{re.escape(name)}$", listed, re.M):
            bad.append(f"{name}: not the registered one")
    bad += [f"not the registered files at the {m}" for m in ("start", "end") if (d / f"{m}.sha256").read_text() != listed]
    bad += [f"registered {x}" for x in wrong(check, d, sha, *(json.loads((d / f"{a}.json").read_text()) for a in ("live", "new")))]
    for part, first, more, games in parts:
        runs, played = {arm: next((d / "runs" / part / arm).glob("foulplay-*")) for arm in ("new", "live")}, {}
        for arm, run in runs.items():
            start = f"args: {d}/{'net' if arm == 'live' else 'new'}.pt {games} --gen 9 --seed {int(seed) + more} --k 12 --fp-iters 200000 --temperature 0.5 --device cuda --deep "
            line = next((x for x in (run / "manifest.txt").read_text().splitlines() if x.startswith("args: ")), "")
            if not line.startswith(start) or " (K=12 " not in line:
                bad.append(f"{part}/{arm}: other settings")
                continue
            played[arm], end = json.JSONDecoder().raw_decode(line[len(start):])  # the search itself, read from what was played
            if not line[len(start) + end:].startswith(" (K=12 "):
                bad.append(f"{part}/{arm}: more settings than registered")
        if len(played) == 2:
            bad += [f"{part}/{x}" for x in wrong(check, d, sha, played["live"], played["new"])]
        when = {arm: re.search(r"\d{8}-\d{6}", run.name)[0] for arm, run in runs.items()}
        if (when["new"] < when["live"]) != (first == "new"):
            bad.append(f"{part}: the arms in the other order")
    return bad


def mean(x):
    m = sum(x) / len(x)
    return 100 * m, 196 * math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1) / len(x))


def main(d):
    if not (d / "STATUS").read_text().splitlines()[-1].endswith("Z COMPLETE"):
        sys.exit("NO SCORE: not complete")
    got = [audit(d / "runs" / p, 504) for p in ("one", "two")]
    if bad := design(d):
        sys.exit(f"NO SCORE: not what was registered: {', '.join(bad)}")
    teams = [{frozenset(t) for t in f["live"]["teams"].values()} for f, _ in got]
    if any(bad for _, bad in got) or teams[0] & teams[1]:
        sys.exit("NO SCORE: not fit, or the same teams in both parts")
    s = {arm: [x for f, _ in got for _, x in sorted(f[arm]["scores"].items())] for arm in ("new", "live")}
    diff = [a - b for a, b in zip(s["new"], s["live"], strict=True)]
    for arm in s:
        print("{}: {:.2f} +- {:.2f}".format(arm, *mean(s[arm])))
    print("new minus live: {:+.2f} +- {:.2f} (95%) over {} pairs".format(*mean(diff), len(diff)), "->", "ON TO THE ARENA TRIAL" if mean(diff)[0] >= -2.5 else "STOP")


if __name__ == "__main__":
    D = Path(sys.argv[2 if sys.argv[1].startswith("--") else 1]).resolve()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code/scripts/netv2_ledger"))
    if sys.argv[1] == "--audit":
        sys.exit(audit(D, int(sys.argv[3]))[1])
    if sys.argv[1] == "--design":
        faults_ = design(D, [p for p in PARTS if p[0] in sys.argv[3:]])
        sys.exit(", ".join(faults_) if faults_ else print("as registered"))
    main(D)
