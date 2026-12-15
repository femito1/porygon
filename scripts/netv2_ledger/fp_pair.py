"""Paired contrasts between validated Foul Play arms (fp_verdict.py arm): python fp_pair.py A.json B.json ...: A minus each B."""
import json
import math
import sys
from pathlib import Path


def load(p):
    return json.loads(Path(p).read_text())


a = load(sys.argv[1])
print(json.dumps({"arm": sys.argv[1].split("/")[-1], **{k: v for k, v in a.items() if k not in ("pair_scores", "teams")}}))
for path in sys.argv[2:]:
    b = load(path)
    keys = sorted(set(a["pair_scores"]) & set(b["pair_scores"]), key=int)
    d = [a["pair_scores"][k] - b["pair_scores"][k] for k in keys]
    m = sum(d) / len(d)
    h = 1.96 * math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d))
    print(json.dumps({"minus": path.split("/")[-1], "b_valid": b["valid"], "pairs": len(keys),
                      "same_teams": sum(a["teams"][k] == b["teams"][k] for k in keys),
                      "gain": round(100 * m, 2), "ci95": [round(100 * (m - h), 2), round(100 * (m + h), 2)]}))
