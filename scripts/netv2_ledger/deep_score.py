"""deep_score.py check FILE NAME NET : is this shard complete, and the registered arm NAME (PHASE-ARM-K) claims to be?
deep_score.py score DIR screen | confirm ARM : scores and paired differences to BASE (DEEP-PREREG.md). Every file is checked again."""
import glob
import gzip
import hashlib
import json
import re
import statistics as st
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from deep_tasks import ARMS, PHASES, SCREEN, task  # noqa: E402

FLAGS = ("mean", "replace", "imported", "minrep", "true_worlds", "no_search", "fast")


def rows(path):
    with (gzip.open if path.endswith(".gz") else open)(path, "rt") as f:
        return [json.loads(x) for x in f]


def check(r, name, net):
    module, seed, n, args = task(name)
    c, want, args = r[0], {}, list(args)
    while args:
        k = args.pop(0)[2:].replace("-", "_")
        want["imported" if k == "import" else k] = args.pop(0) if args and not args[0].startswith("--") else "True"
    if module == "honest":
        want |= {"universes": "16", "leaf_net": "None", "probe_net": "None", "dump": "None"}
        assert c["sha"]["leaf"] == net, "leaf network"
    assert c["kind"] == "config" and c["seed"] == str(seed) and c["pairs"] == str(n), "seed or size"
    assert (c["sha"]["net"] if isinstance(c["sha"], dict) else c["sha"]) == net, "network"
    assert ("worlds" in c) == (module == "deep") and all(c.get(k) == v for k, v in want.items()), "arm settings"
    assert all(c.get(k, "False") == want.get(k, "False") for k in FLAGS), "arm flags"
    assert c["tau"] == "0.01" and c["min_prob"] == "0.01" and c["temperature"] == "0.5", "search settings"
    assert sorted(x["id"] for x in r if x["kind"] == "game") == sorted(f"{p}:{s}" for p in range(n) for s in (0, 1)), "games"
    assert r[-1]["kind"] == "end", "no end record"


def pairs(r):
    g = {}
    for x in r:
        if x["kind"] == "game":
            g.setdefault(int(x["id"].split(":")[0]), []).append(x["score"])
    return {k: sum(v) / 2 for k, v in g.items()}


def interval(x):
    m, h = st.mean(x), 1.96 * st.stdev(x) / len(x) ** .5
    return f"{100 * m:6.2f} [{100 * (m - h):.2f}, {100 * (m + h):.2f}]"


def score(root, phase, arm=None):
    net = hashlib.sha256((Path(root) / "net.pt").read_bytes()).hexdigest()
    arms, (_, shards, size) = (list(SCREEN) if phase == "screen" else [arm, "BASE"]), PHASES[phase]
    data, info, why = {a: {} for a in arms}, {a: Counter() for a in arms}, {a: Counter() for a in arms}
    for f in glob.glob(f"{root}/done/{phase}-*.jsonl.gz"):
        name = re.fullmatch(r"(.*)\.jsonl\.gz", Path(f).name)[1]
        _, a, k = name.split("-")
        r = rows(f)
        check(r, name, net)
        data[a].update({(int(k), p): s for p, s in pairs(r).items()})
        for x in r:
            if x["kind"] == "game":
                info[a].update(games=1, searched=x["searched"], changed=x["changed"])
            elif x["kind"] == "end":
                info[a].update(errors=x["errors"], moves=x.get("void_roots", 0), switches=x.get("void_switches", 0))
                why[a].update(x.get("why", {}))
    common = sorted(set.intersection(*(set(d) for d in data.values())))
    enough = len(common) >= .98 * shards * size
    print(f"{len(common)} of {shards * size} pairs are complete in all {len(arms)} arms:", "enough" if enough else "NO VERDICT (98% needed)")
    if len(common) < 2:
        return
    for a in arms:
        i = info[a]
        print(f"{a:5s} vs raw {interval([data[a][k] for k in common])}   minus BASE {interval([data[a][k] - data['BASE'][k] for k in common]) if a != 'BASE' else '-':24s}"
              f"   per game: searched {i['searched'] / i['games']:.1f}, changed {i['changed'] / i['games']:.1f}; not searched: {i['moves']} moves, {i['switches']} replacements in {i['games']} games;"
              f" errors {i['errors']}; failed worlds and forks {dict(why[a].most_common(6))}")


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check(rows(sys.argv[2]), sys.argv[3], hashlib.sha256(Path(sys.argv[4]).read_bytes()).hexdigest())
    else:
        score(*sys.argv[2:])
