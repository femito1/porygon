"""Our record on pkmn.bot by opponent, from the arena's public list of battles."""
import json
import sys
import urllib.request
from collections import defaultdict

NAME = sys.argv[1] if len(sys.argv) > 1 else "femito-porygon"
rows, before = [], None
while True:
    url = f"https://pkmn.bot/api/battles?bot={NAME}&limit=100" + (f"&before={before}" if before else "")
    page = json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "bot-record/1.0"}), timeout=30))
    rows += page["battles"]
    before = page.get("nextBefore")
    if not before:
        break
t = defaultdict(lambda: [0, 0, 0.0, 0])
for b in rows:
    if not b.get("rated", True) or b["status"] != "finished":
        continue
    i = "p1" if b["p1"]["bot"]["name"] == NAME else "p2"
    foe = b["p2" if i == "p1" else "p1"]
    x = t[foe["bot"]["name"]]
    x[0] += 1
    x[1] += b["winner"] == i
    x[2] += foe["ratingBefore"] or 1500
    x[3] += b["endReason"] != "normal"
for foe, (n, w, r, odd) in sorted(t.items(), key=lambda kv: -kv[1][0]):
    print(f"{foe:24s} {w:4d}-{n - w:<4d} {100 * w / n:5.1f}%  rating {r / n:.0f}" + (f"  ({odd} not ended normally)" if odd else ""))
n, w = sum(x[0] for x in t.values()), sum(x[1] for x in t.values())
print(f"{'all':24s} {w:4d}-{n - w:<4d} {100 * w / max(n, 1):5.1f}%")
d = json.load(urllib.request.urlopen(urllib.request.Request(f"https://pkmn.bot/api/bots/{NAME}", headers={"User-Agent": "bot-record/1.0"}), timeout=30))
print(d["standings"])
