import json
import sys

import numpy as np

pairs, searched, changed, claimed, errors = {}, 0, 0, 0.0, 0
for f in sys.argv[1:]:
    for line in open(f):
        r = json.loads(line)
        errors += r["kind"] == "error"
        if r["kind"] == "game":
            pairs.setdefault((f, r["id"].split(":")[0]), []).append(r["score"])
            searched, changed, claimed = searched + r.get("searched", 0), changed + r.get("changed", 0), claimed + r.get("claimed", 0)
x = np.array([np.mean(v) for v in pairs.values() if len(v) == 2])
se = x.std(ddof=1) / len(x) ** .5
print(json.dumps({"pairs": len(x), "unpaired": len(pairs) - len(x), "score": round(100 * x.mean(), 2),
                  "ci95": [round(100 * (x.mean() + s * 1.96 * se), 2) for s in (-1, 1)], "searched_per_game": searched / (2 * len(x)),
                  "changed_share": changed / max(searched, 1), "claimed_points_per_game": 100 * claimed / (2 * len(x)), "errors": errors}, indent=1))
