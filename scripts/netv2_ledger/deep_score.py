"""deep_score.py check FILE NAME NET : is this shard complete, and the registered arm NAME (PHASE-ARM-K) claims to be?
deep_score.py score DIR screen | confirm ARM | persona | ceiling | free | informed [ARM,ARM] : scores and paired differences to BASE (DEEP-PREREG.md). Every file is checked again."""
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
from deep_tasks import NETS, PHASES, SCREEN, task  # noqa: E402

FLAGS = ("mean", "replace", "imported", "minrep", "true_worlds", "no_search", "fast", "exact", "counter", "deduce")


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
    assert all(c.get(k, v) == want.get(k, v) for k, v in (("first", "0.5"), ("later", "0.5"), ("foe_depth", "0"), ("foe_worlds", "32"))), "the simulated or the real opponent"
    assert all(c.get(k, "None") == want.get(k, "None") and c.get(f"{k}_sha") == NETS.get(want.get(k)) for k in ("foe_net", "other", "mirror")), "the second networks"
    assert c.get("know", "None") == want.get("know", "None"), "what the search is told"
    assert float(c.get("trust", "0.0")) == float(want.get("trust", "0.0")), "weight of the past orders"
    assert name.split("-")[0] not in ("persona", "ceiling", "free", "informed", "raresearch", "raresmoke", "sightsearch", "sightsmoke", "twin", "twinnew", "twinsmoke", "size", "sizenew", "sizesmoke", "counter", "countersmoke", "main7085", "deduce", "deducesmoke") or (r[-1]["errors"] == 0 and {"first", "later", "foe_depth", "foe_worlds"} <= set(c)), "errors, or an old program"
    assert all(c.get(k, "False") == want.get(k, "False") for k in FLAGS), "arm flags"
    assert c["tau"] == want.get("tau", "0.01") and c["min_prob"] == want.get("min_prob", "0.01") and c["temperature"] == "0.5", "search settings"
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
    arms, (_, shards, size) = (list(SCREEN) if phase == "screen" else ["MIX", "R11", "R55"] if phase == "persona" else ["ITEMS", "SEEN", "MIX"] if phase == "ceiling" else [*(arm.split(",") if arm else ["INFORMED", "EXACT"] if phase == "informed" else ["FREE"]), "MIX"] if phase in ("free", "informed") else [arm, "BASE"]), PHASES[phase]
    base, foe = ("R55", "its searching foe") if phase == "persona" else ("MIX", "its searching foe") if phase in ("ceiling", "free", "informed") else ("BASE", "raw"), {a: [] for a in arms}
    base, rival = base
    low = {a: Counter() for a in arms}
    data, info, why = {a: {} for a in arms}, {a: Counter() for a in arms}, {a: Counter() for a in arms}
    for f in glob.glob(f"{root}/done/{phase}-*.jsonl.gz"):
        name = re.fullmatch(r"(.*)\.jsonl\.gz", Path(f).name)[1]
        _, a, k = name.split("-")
        if a not in arms:
            continue
        r = rows(f)
        check(r, name, net)
        data[a].update({(int(k), p): s for p, s in pairs(r).items()})
        for x in r:
            if x["kind"] == "game":
                info[a].update(games=1, searched=x["searched"], changed=x["changed"])
            elif x["kind"] == "root":
                low[a].update({0: x["prior"][str(x["best"])] < .01, 1: 1})
            elif x["kind"] == "foe":
                foe[a].append(x["p"])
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
        print(f"{a:5s} vs {rival} {interval([data[a][k] for k in common])}   minus {base} {interval([data[a][k] - data[base][k] for k in common]) if a != base else '-':24s}"
              f"   per game: searched {i['searched'] / i['games']:.1f}, changed {i['changed'] / i['games']:.1f}; not searched: {i['moves']} moves, {i['switches']} replacements in {i['games']} games;"
              f" errors {i['errors']}; failed worlds and forks {dict(why[a].most_common(6))}"
              + (f"; the foe's order had a probability below 2% in {100 * sum(p < .02 for p in foe[a]) / len(foe[a]):.1f}% of its searches" if foe[a] else ""))
    if phase == "ceiling":
        print(f"SEEN minus ITEMS {interval([data['SEEN'][k] - data['ITEMS'][k] for k in common])}; not told (worlds): "
              f"{ {a: {w: n for w, n in why[a].items() if w.startswith('untold')} for a in ('ITEMS', 'SEEN')} }")
    if phase in ("free", "informed"):
        z = 2.24 if len(arms) > 2 else 1.96  # two arms against MIX: 97.5% each
        for a in arms[:-1]:
            d = [data[a][k] - data[base][k] for k in common]
            m, h = 100 * st.mean(d), 100 * z * st.stdev(d) / len(d) ** .5
            print(f"{a} minus MIX, {97.5 if z > 2 else 95}%: {m:+.2f} [{m - h:+.2f}, {m + h:+.2f}]; picks with a prior below 1%: {100 * low[a][0] / max(1, low[a][1]):.1f}%")
        if {"INFORMED", "EXACT"} <= set(arms):
            print("INFORMED minus EXACT", interval([data["INFORMED"][k] - data["EXACT"][k] for k in common]))
    if phase == "persona" and enough:
        verdict({a: [data[a][k] - data[base][k] for k in common] for a in ("MIX", "R11")})


def verdict(x):
    """PERSONA-PREREG.md: the arm with the higher mean among MIX and R11 (MIX if equal), 97.5% intervals; ADOPT goes before KEEP."""
    ends = {a: (st.mean(d), 2.24 * st.stdev(d) / len(d) ** .5) for a, d in x.items()}
    best = max(("MIX", "R11"), key=lambda a: ends[a][0])
    m, h = ends[best]
    print("97.5% intervals:", {a: [round(100 * v, 2) for v in (m - h, m + h)] for a, (m, h) in ends.items()})
    print("ADOPT " + best if m - h > 0 else "KEEP R55" if all(m + h < .01 for m, h in ends.values()) else "OPEN")


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check(rows(sys.argv[2]), sys.argv[3], hashlib.sha256(Path(sys.argv[4]).read_bytes()).hexdigest())
    else:
        score(*sys.argv[2:])
