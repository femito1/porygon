from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
import statistics
import sys

def recount(path, games, seed):
    with gzip.open(path, "rt") as f:
        rows = [json.loads(line) for line in f]
    config = rows[0]
    assert (config["seed"], config["games"], config["replicates"]) == (seed, games, 8), path
    originals = {}
    groups = defaultdict(dict)
    roots = {}
    for row in rows[1:-1]:
        if row["kind"] == "original":
            assert row["id"] not in originals and row["terminal"] and not row["truncated"]
            originals[row["id"]] = row
        elif row["kind"] == "root":
            assert row["game"] not in roots and row["turn"] == 5, row
            roots[row["game"]] = row
        elif row["kind"] == "continuation":
            game, turn, rep, arm = map(int, row["id"].split(":"))
            assert turn == 5 and 0 <= rep < 8 and arm not in groups[game, rep]
            assert row["terminal"] and not row["truncated"], row
            groups[game, rep][arm] = row
        else:
            raise AssertionError(row)
    assert set(originals) == set(range(games))
    assert set(roots) <= set(originals)
    assert set(groups) == {(g,r) for g, root in roots.items() if len(root["candidates"]) > 1 for r in range(8)}
    outcome = {"p1": 1, "p2": 0, "": .5}
    values = {}
    traps = Counter()
    for game, root in roots.items():
        vals = [[] for _ in root["candidates"]]
        simseeds = set()
        if len(vals) > 1:
            for rep in range(8):
                arms = groups[game, rep]
                assert len(arms) == len(vals)
                sub_seeds = set()
                for arm, val in enumerate(vals):
                    row = arms[arm]
                    sub_seeds.add(tuple(row["root_seed"]))
                    assert row["root_choices"] == [
                        {"side": 0, "action": root["candidates"][arm]},
                        {"side": 1, "action": root["opponent_actions"][rep]},
                    ]
                    val.append(outcome[row["winner"]])
                    if row["root_traps"]:
                        traps[game] += 1
                assert len(sub_seeds) == 1 and sub_seeds.isdisjoint(simseeds)
                simseeds.update(sub_seeds)
        means = [statistics.mean(v) if v else 0 for v in vals]
        matrix = root["ranker_features"]
        assert len(matrix) == len(vals) and all(len(r) == 9 for r in matrix)
        values[game] = (matrix, [v - means[0] for v in means])
    branches = sum(len(arms) for arms in groups.values())
    assert rows[-1] == {"kind": "end", "games": games, "branches": branches, "failures": 0}
    return values, {"seed":seed,"games":games,"roots":len(roots),"branches":branches,"trap_roots":len(traps),
                    "trap_trajectories":sum(traps.values()),"sha256":config["sha256"]}

def interval(values):
    mean=statistics.mean(values)
    radius=1.96 * statistics.stdev(values) / math.sqrt(len(values))
    return [mean, [mean-radius, mean+radius]]

p=Path(sys.argv[1])
recovered=p/"recovery"
verdict=json.loads((recovered/"VERDICT.json").read_text())
cohorts={}
for name,games,seed in [("train",256,8264850),("primary",384,8264851),("shift",384,8264852)]:
    cohort_dir = p if name == "train" else recovered
    values, info = recount(cohort_dir/f"{name}.jsonl.gz", games, seed)
    cohorts[name]=info
    if name=="train":
        continue
    v=next(v for v in verdict["holdouts"] if v["seed"]==seed)
    w=verdict["weights"]
    assert v["opponent_sha256"]==info["sha256"][1]
    ranker, greedy = [], []
    for i in range(games):
        if i not in values:
            ranker.append(0)
            greedy.append(0)
            continue
        matrix,deltas=values[i]
        ranker.append(deltas[max(range(len(deltas)),key=lambda j:sum((a-b)*c for a,b,c in zip(matrix[j],matrix[0],w,strict=True)))])
        greedy.append(deltas[max(range(len(deltas)),key=lambda j:matrix[j][0])])
    for k, x in [("ranker_over_raw",ranker),("greedy_over_raw",greedy),
                 ("ranker_over_greedy",[a-b for a,b in zip(ranker,greedy,strict=True)])]:
        est, ci=interval(x)
        assert max(abs(a-b) for a,b in zip([est,*ci],[v[k][0],*v[k][1]],strict=True))<1e-12,(k,name)
        info[k]=[est,ci]
a=cohorts["primary"]
b=cohorts["shift"]
m,(lo,hi)=a["ranker_over_raw"]
decision=("ADVANCE" if m>=.01 and lo>0 and a["ranker_over_greedy"][0]>0 and b["ranker_over_raw"][0]>=0
          else "STOP" if hi<.01 else "INCONCLUSIVE")
assert decision==verdict["decision"]
print(json.dumps({"decision":decision,"cohorts":cohorts}, indent=2))
