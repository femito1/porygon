"""Audit matched checkpoint screens and measure losses before a fixed turn."""

import argparse
import gzip
import json
from pathlib import Path
import statistics

SCORES = {"A": 1.0, "B": 0.0, "tie": 0.5}


def load(path, pairs):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    assert len(rows) == pairs
    indexed = {r["pair"]: r for r in rows}
    assert set(indexed) == set(range(pairs))
    for r in indexed.values():
        assert len(r["games"]) == 2
        assert all(not g["void"] and not g["truncated"] and g["winner"] in SCORES for g in r["games"])
        assert r["score"] == statistics.mean(SCORES[g["winner"]] for g in r["games"])
    return indexed


def measure(rows):
    total = len(rows)
    normal = statistics.NormalDist()

    def summary(values, level):
        mean = statistics.mean(values)
        margin = normal.inv_cdf((1 + level) / 2) * statistics.stdev(values) / total**0.5
        return {"estimate": mean, "interval": [mean - margin, mean + margin]}

    scores = [row["score"] for row in rows.values()]
    result = summary(scores, 0.975)
    early = {side: [sum(g["winner"] == side and g["turns"] < 25 for g in row["games"]) / 2
                    for row in rows.values()] for side in ("A", "B")}
    a, b = early["A"], early["B"]
    return {"pairs": total, "candidate_score_97_5": result,
            "candidate_score_95": summary(scores, 0.95),
            "candidate_score_above_gate": result["estimate"] >= 0.52 and result["interval"][0] > 0.5,
            "candidate_early_losses": statistics.mean(b), "incumbent_early_losses": statistics.mean(a),
            "early_loss_reduction_95": summary([x - y for x, y in zip(a, b, strict=True)], 0.95)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("g9q", type=Path)
    parser.add_argument("p4", type=Path)
    parser.add_argument("--pairs", type=int, default=1024)
    args = parser.parse_args()
    g9q, p4 = (load(path, args.pairs) for path in (args.g9q, args.p4))
    for pair in g9q:
        assert all(g9q[pair][key] == p4[pair][key] for key in ("seed", "team_seed"))
    print(json.dumps({"g9q_4920": measure(g9q), "g9p4_2800": measure(p4)}, indent=2, allow_nan=False))
