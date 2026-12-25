"""python -m scripts.pkmnbot.trial_score TRIAL A B FIRST N [LIST.json] [--harm] : B minus A on the arena (TRIAL2-PREREG.md).
From the arena's own public list, so that no battle is missing because our process died: the first N rated battles from number FIRST on, in the order in which they began; the arm follows from the number.
Before all N are finished only losses for another reason than a normal end are shown (the safety look), no score and no count of normal losses. LIST.json: a saved list in place of the arena's.
--harm: a safety look at the first N; it says only whether to stop (the upper end of B minus A is below 0), no number.
Two arms only: with more, the arm of a battle follows from all their names."""
import json
import math
import sys
import urllib.request
from collections import Counter, defaultdict

from scripts.pkmnbot.arms import pick

NAME = "femito-porygon"


def battles(first):
    rows, before = [], None
    while before is None or before > first:
        url = f"https://pkmn.bot/api/battles?bot={NAME}&limit=100" + (f"&before={before}" if before else "")
        page = json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "bot-record/1.0"}), timeout=30))
        rows += page["battles"]
        if not (before := page.get("nextBefore")):
            break
    return rows


def main(trial, a, b, first, n, saved=None, harm=False):
    first, n = int(first), int(n)
    listed = {r["id"]: r for r in (json.load(open(saved)) if saved else battles(first)) if r["id"] >= first and r.get("rated", True)}
    rows = []
    for i, r in sorted(listed.items())[:n]:
        me, foe = ("p1", "p2") if r["p1"]["bot"]["name"] == NAME else ("p2", "p1")
        done = r["status"] == "finished"
        rows.append((pick(trial, (a, b), f"battle-gen9randombattle-{i}"), r[foe]["bot"]["name"], None if not done else 1.0 if r["winner"] == me else .5 if r["winner"] not in ("p1", "p2") else 0.0, r.get("endReason"), r["status"]))
    open_ = Counter(r[4] for r in rows if r[2] is None)
    print(f"{len(rows)} of {n} battles of {trial} from number {first} on; not finished: {dict(open_)}")
    for arm in (a, b):
        lost = Counter(r[3] for r in rows if r[0] == arm and r[2] == 0)
        whole = len(rows) == n and not open_ and not harm
        print(f"{arm:6s} {sum(r[0] == arm for r in rows)} battles; lost{'' if whole else ', other than normally'}, by the reason of the end: {({k: v for k, v in lost.items() if whole or k != 'normal'})}")
    if len(rows) < n or open_:
        raise SystemExit("too early: no score")
    foes = defaultdict(lambda: {a: [], b: []})
    for arm, foe, score, *_ in rows:
        foes[foe][arm].append(score)
    for arm in () if harm else (a, b):
        x = [r[2] for r in rows if r[0] == arm]
        print(f"{arm:6s} {100 * sum(x) / len(x):.1f}%")
    top = var = weight = 0.0
    for x in foes.values():
        n0, n1 = len(x[a]), len(x[b])
        if n0 and n1:
            w, p = n0 * n1 / (n0 + n1), sum(x[a] + x[b]) / (n0 + n1)
            top += w * (sum(x[b]) / n1 - sum(x[a]) / n0)
            var += w * w * p * (1 - p) * (1 / n0 + 1 / n1)  # the opponent's pooled rate: a rate of 0 or 1 in a small cell must not count as certain
            weight += w
    if not weight:
        raise SystemExit("no opponent has met both arms")
    d, h = top / weight, 1.96 * math.sqrt(var) / weight
    if harm:
        return print("STOP: B is worse" if d + h < 0 else "go on")
    print(f"{b} - {a}, within opponents: {100 * d:+.2f} [{100 * (d - h):+.2f}, {100 * (d + h):+.2f}] points")
    return d, h


if __name__ == "__main__":
    main(*[x for x in sys.argv[1:] if x != "--harm"], harm="--harm" in sys.argv)
