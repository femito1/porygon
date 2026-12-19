"""Where do our arena games slip away? From values.py's output: V = our network's win probability at each of our decisions.
For every game  result - V(first) = sum of the steps V(next) - V(now), the last step ending at the result. If V were right for these opponents and we played as it assumes, the mean step would be 0
in every group of positions that is defined by what was known BEFORE the step. A group with a mean below 0 is a place where V promises more than we get (misjudged, or outplayed there), and
share = steps x mean says how much of the whole shortfall it carries. Groups by the opponent's order or by chance events are not neutral in this sense, so they are marked (after) and only describe.
python -m scripts.netv2_arena.where MOVES.json V.jsonl..."""
import json
import re
import sys
from collections import defaultdict

import numpy as np

MOVES = json.load(open(sys.argv[1]))  # id -> [category, setup, heals]


def to_id(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


class Field:
    """What both players can see, read from the messages."""

    def __init__(self, seat):
        self.me, self.dead, self.seen, self.moves, self.boost, self.hp, self.tera, self.rocks, self.active, self.status = f"p{seat + 1}", defaultdict(int), defaultdict(set), defaultdict(set), defaultdict(lambda: defaultdict(int)), {}, {}, defaultdict(int), {}, {}

    def read(self, message):
        for x in message.split("\n"):
            p = x.split("|")
            if len(p) < 3:
                continue
            s = p[2][:2]
            if p[1] in ("switch", "drag", "replace"):
                self.active[s] = p[2].split(": ", 1)[-1]
                self.seen[s].add(self.active[s])
                self.boost[s].clear()
                if len(p) > 4:
                    self.health(s, p[4])
            elif p[1] in ("-damage", "-heal", "-sethp") and len(p) > 3:
                self.health(s, p[3])
            elif p[1] == "move" and "[from]" not in x:
                self.moves[s, self.active.get(s)].add(to_id(p[3]))
            elif p[1] == "faint":
                self.dead[s] += 1
                self.hp[s, p[2].split(": ", 1)[-1]] = 0.0
            elif p[1] in ("-boost", "-unboost"):
                self.boost[s][p[3]] += (1 if p[1] == "-boost" else -1) * int(p[4])
            elif p[1] in ("-clearboost", "-clearallboost", "-clearnegativeboost"):
                for k in ([s] if p[1] != "-clearallboost" else ["p1", "p2"]):
                    self.boost[k].clear()
            elif p[1] == "-terastallize":
                self.tera[s] = True
            elif p[1] == "-sidestart" and ("Rock" in p[3] or "Spikes" in p[3] or "Web" in p[3]):
                self.rocks[s] += 1
            elif p[1] == "-sideend" and ("Rock" in p[3] or "Spikes" in p[3] or "Web" in p[3]):
                self.rocks[s] = 0

    def health(self, s, text):
        a, _, b = text.split(" ")[0].partition("/")
        self.hp[s, self.active.get(s)] = float(a) / float(b) if b else 0.0

    def before(self, v, turn, move, choice):
        me, foe = self.me, "p2" if self.me == "p1" else "p1"
        lead = self.dead[foe] - self.dead[me]
        up = lambda s: sum(n for k, n in self.boost[s].items() if k in ("atk", "spa", "spe", "def", "spd") and n > 0)
        known = len(self.moves[foe, self.active.get(foe)])
        kind = choice.split(" ")
        mine = "forced switch" if not move else "switch" if kind[0] == "switch" else "tera + move" if "terastallize" in choice else {"Status": "status move"}.get(MOVES.get(kind[1], ["?"])[0], "attack")
        if mine == "status move":
            mine += ": setup" if MOVES[kind[1]][1] else ": heal" if MOVES[kind[1]][2] else ": other"
        return {"turn": "1-3" if turn <= 3 else "4-8" if turn <= 8 else "9-15" if turn <= 15 else "16-25" if turn <= 25 else "26-40" if turn <= 40 else "41+",
                "our V": f"{min(int(v * 5), 4) * .2:.1f}+", "Pokemon lead": str(int(np.clip(lead, -3, 3))), "foes seen": str(len(self.seen[foe])), "moves known of the foe's active": str(min(known, 4)),
                "Tera left": ("we" if not self.tera.get(me) else "-") + "/" + ("they" if not self.tera.get(foe) else "-"),
                "boosts of actives": ("we " if up(me) else "") + ("they" if up(foe) else "") or "none", "hazards": ("ours " if self.rocks[me] else "") + ("theirs" if self.rocks[foe] else "") or "none",
                "active hp": f"we {'low' if self.hp.get((me, self.active.get(me)), 1) < .5 else 'high'}, they {'low' if self.hp.get((foe, self.active.get(foe)), 1) < .5 else 'high'}",
                "our choice": mine}


def after(messages, foe):
    for x in "\n".join(messages).split("\n"):
        p = x.split("|")
        if len(p) > 3 and p[2].startswith(foe) and "[from]" not in x:
            if p[1] == "-terastallize":
                return "Tera"
            if p[1] == "switch":
                return "switch"
            if p[1] == "move":
                c = MOVES.get(to_id(p[3]), ["?", 0, 0])
                return "setup" if c[1] else "heal" if c[2] else "other status" if c[0] == "Status" else "attack"
    return "nothing seen"


def excess(game, d, v, tags, N):
    """A stronger opponent costs something everywhere, most where much is open. Take out the mean step of each opponent x V x turn cell; what a group keeps is its own."""
    cell = np.unique(np.array([f"{t['opponent']}|{t['turn']}|{int(x * 10)}" for t, x in zip(tags, v)]), return_inverse=True)[1]
    r = d - (np.bincount(cell, d) / np.bincount(cell))[cell]
    out = []
    strong = np.array([t["opponent"].startswith(("Missing", "awsome")) for t in tags])
    for name in tags[0]:
        if name in ("opponent", "turn", "our V", "last step"):
            continue
        tag = np.array([t[name] for t in tags])
        for t in set(tag):
            row = []
            for at in (tag == t, (tag == t) & strong, (tag == t) & ~strong, (tag == t) & (game % 2 == 0), (tag == t) & (game % 2 == 1)):
                per = np.bincount(game[at], r[at], N)
                row.append((100 * per.sum() / max(at.sum(), 1), 100 * per.sum() / len(np.unique(game[strong if len(row) == 1 else ~strong if len(row) == 2 else slice(None)])), per.sum() / max(np.sqrt((per ** 2).sum()), 1e-9)))
            out.append((row[0][2], name, t, (tag == t).sum(), row))
    print("\nBeyond the general shortfall (opponent x V x turn taken out): per step x100, points a game, z; then per step x100 and z against the strong four, against the others, in even and odd games")
    for z, name, t, n, row in sorted(out):
        print(f"  {name:32s} {t:24s} {n:6d} {row[0][0]:+6.2f} {row[0][1]:+6.2f} {z:+5.1f} |" + " |".join(f" {a:+6.2f} {c:+5.1f}" for a, _, c in row[1:]))


def main():
    games = [json.loads(x) for f in sys.argv[2:] for x in open(f)]
    games = [g for g in games if g["rows"] and g["won"] in (0, 1)]
    steps, first = [], []
    for n, g in enumerate(games):
        field, at, rows = Field(g["seat"]), 0, g["rows"]
        first.append((rows[0]["v"], g["won"]))
        for k, r in enumerate(rows):
            for m in g["events"][at:r["at"]]:
                field.read(m)
            at = r["at"]
            end = k + 1 == len(rows)
            d = (g["won"] if end else rows[k + 1]["v"]) - r["v"]
            tags = field.before(r["v"], r["turn"], r["move"], r["choice"])
            tags["foe's order (after)"] = after(g["events"][at:None if end else rows[k + 1]["at"]], "p2" if field.me == "p1" else "p1")
            tags["Tera left x our choice"] = tags["Tera left"] + " " + tags["our choice"]
            tags["boosts x our choice"] = tags["boosts of actives"] + ": " + tags["our choice"]
            tags |= {"opponent": g["foe"], "search": str(g["arm"]), "last step": str(end)}
            steps.append((n, d, r["v"], g["won"], tags))
    first, N = np.array(first), len(games)
    print(f"{N} games, {len(steps)} decisions. V at the first decision {first[:, 0].mean():.3f}, won {first[:, 1].mean():.3f}: shortfall {100 * (first[:, 1] - first[:, 0]).mean():+.1f} points a game")
    game, d, v, won = (np.array([s[i] for s in steps]) for i in range(4))
    print("\nIs V right? By V: how often the game was really won (standard error by games)")
    for lo in np.arange(0, 1, .1):
        at = (v >= lo) & (v < lo + .1)
        w = np.array([won[at & (game == g)][0] for g in np.unique(game[at])]) if at.sum() < 0 else won[at]
        print(f"  {lo:.1f}-{lo + .1:.1f}  {at.sum():6d} positions of {len(np.unique(game[at])):4d} games: V {v[at].mean():.3f}  won {w.mean():.3f}")
    for name in steps[0][4]:
        print(f"\n{name}: steps, mean step x100 +- 1.96 se, share of the shortfall in points a game")
        tag = np.array([s[4][name] for s in steps])
        for t in sorted(set(tag)):
            at = tag == t
            per = np.bincount(game[at], d[at], N)
            m = per.sum() / at.sum()
            se = np.sqrt(((per - m * np.bincount(game[at], minlength=N)) ** 2).sum()) / at.sum()
            print(f"  {t:24s} {at.sum():6d}  {100 * m:+6.2f} +- {196 * se:4.2f}   {100 * per.sum() / N:+6.2f}")

    excess(game, d, v, [s[4] for s in steps], N)


if __name__ == "__main__":
    main()
