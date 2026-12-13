from collections import Counter
import gzip
import json
import math
import statistics
import sys

with gzip.open(sys.argv[1], "rt") as f:
    records = [json.loads(line) for line in f]
counts = Counter(row["kind"] for row in records)
assert counts["config"] == counts["end"] == 1 and counts["original"] == 512
config = records[0]
assert (config["proposal"], config["seed"], config["games"], config["replicates"]) == ("opening-modal", 8264876, 512, 8)
original = {r["id"]: r for r in records if r["kind"] == "original"}
assert set(original) == set(range(512))
root = {r["game"]: r for r in records if r["kind"] == "root"}
terminal = {tuple(map(int, r["id"].split(":"))): r for r in records if r["kind"] == "continuation"}
assert len(terminal) == counts["continuation"] == records[-1]["branches"]
assert records[-1]["failures"] == 0
results = []
score = {"p1":1, "p2":0, "":.5}
for game in range(512):
    row = root.get(game)
    wins = []
    if row and row["forecast"]["reason"] == "override":
        seen = set()
        for rep in range(8):
            a,b=(terminal.pop((game,1,rep,arm)) for arm in (0,1))
            assert a["terminal"] and b["terminal"] and not (a["truncated"] or b["truncated"])
            seed = tuple(a["root_seed"])
            assert seed not in seen and seed == tuple(b["root_seed"])
            seen.add(seed)
            assert a["root_choices"][1] == b["root_choices"][1] == {"side":1,"action":row["opponent_actions"][rep]}
            assert [x["root_choices"][0]["action"] for x in (a,b)] == row["candidates"]
            wins.append(score[b["winner"]]-score[a["winner"]])
    results.append(statistics.mean(wins) if wins else 0)
assert not terminal
m = statistics.mean(results)
radius = 1.96 * statistics.stdev(results) / math.sqrt(512)
bounds = [m-radius,m+radius]
decision = "ADVANCE" if m>=.01 and bounds[0]>0 else "STOP" if bounds[1]<.01 else "INCONCLUSIVE"
with open(sys.argv[2]) as f:
    v=json.load(f)
a=v["audit"]["by_turn"]["1"]
assert v["decision"]==decision
assert all(abs(x-y)<1e-12 for x,y in zip([m,*bounds],[a["alternate_minus_baseline"],*a["normal_ci95"]],strict=True))
print(json.dumps({"counts":counts,"terminal_score_gain":m,"paired_ci95":bounds,"decision":decision},indent=2))
