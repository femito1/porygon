"""score.py DIR : new minus live against Foul Play, once (netv2_sight/SEARCH-PREREG.md, "Added 2026-12-24"): on to the arena trial if it is at least -2.5, otherwise stop.
score.py --audit RUNS GAMES : the faults of both arms of one part, no result.
A tie counts one half. Nothing is printed about a result unless the runner ended with COMPLETE and both parts pass fp_audit.py, each arm against the other.
Before that, each arm must have been played with its own network, seed and settings (the runs' manifests), in the registered order, with the registered files before and after."""
import math
import re
import sys
from pathlib import Path

D = Path(sys.argv[2 if sys.argv[1] == "--audit" else 1]).resolve()
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code/scripts/netv2_ledger"))
from fp_audit import facts, faults  # noqa: E402


def audit(part, games):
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


def design():
    """What the manifests, the folder dates and the lists of files say against run.sh."""
    status, listed, bad = (D / "STATUS").read_text(), (D / "REGISTRATION.sha256").read_text(), []
    seed, sha = re.search(r"prepared, seed (\d+), new network (\w{16})", status).groups()
    for name, want in (("net.pt", "363404a17d7a2527"), ("P4.pt", "48926a2c88fe211a"), ("new.pt", sha)):
        if not re.search(rf"^{want}\w* +{re.escape(name)}$", listed, re.M):
            bad.append(f"{name}: another network")
    bad += [f"not the registered files at the {m}" for m in ("start", "end") if (D / f"{m}.sha256").read_text() != listed]
    for part, first, n in (("one", "new", int(seed)), ("two", "live", int(seed) + 10)):
        runs = {arm: next((D / "runs" / part / arm).glob("foulplay-*")) for arm in ("new", "live")}
        for arm, run in runs.items():
            args = (f"args: {D}/{'net' if arm == 'live' else 'new'}.pt 504 --gen 9 --seed {n} --k 12 --fp-iters 200000 --temperature 0.5 --device cuda --deep "
                    '{"weights": [' + ", ".join(["0.125"] * 8) + f'], "worlds": 64, "chunk": 64, "seconds": 19, "device": "cuda", "first": 1.0, "later": 1.0, "other": "{D}/P4.pt", "min_prob": 0.01, "tau": 0.01}} (K=12 ')
            if not any(line.startswith(args) for line in (run / "manifest.txt").read_text().splitlines()):
                bad.append(f"{part}/{arm}: other settings")
        when = {arm: re.search(r"\d{8}-\d{6}", run.name)[0] for arm, run in runs.items()}
        if (when["new"] < when["live"]) != (first == "new"):
            bad.append(f"{part}: the arms in the other order")
    return bad


def mean(x):
    m = sum(x) / len(x)
    return 100 * m, 196 * math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1) / len(x))


if sys.argv[1] == "--audit":
    sys.exit(audit(D, int(sys.argv[3]))[1])
if not (D / "STATUS").read_text().splitlines()[-1].endswith("Z COMPLETE"):
    sys.exit("NO SCORE: not complete")
got = [audit(D / "runs" / p, 504) for p in ("one", "two")]
if wrong := design():
    sys.exit(f"NO SCORE: not what was registered: {', '.join(wrong)}")
teams = [{frozenset(t) for t in f["live"]["teams"].values()} for f, _ in got]
if any(bad for _, bad in got) or teams[0] & teams[1]:
    sys.exit("NO SCORE: not fit, or the same teams in both parts")
s = {arm: [x for f, _ in got for _, x in sorted(f[arm]["scores"].items())] for arm in ("new", "live")}
d = [a - b for a, b in zip(s["new"], s["live"], strict=True)]
for arm in s:
    print("{}: {:.2f} +- {:.2f}".format(arm, *mean(s[arm])))
print("new minus live: {:+.2f} +- {:.2f} (95%) over {} pairs".format(*mean(d), len(d)), "->", "ON TO THE ARENA TRIAL" if mean(d)[0] >= -2.5 else "STOP")
