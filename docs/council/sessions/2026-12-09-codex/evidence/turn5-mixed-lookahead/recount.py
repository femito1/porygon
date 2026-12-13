"""Independently recount the registered turn-five mixed gate from archived records."""

import gzip
import json
import math
import statistics
import sys
from collections import Counter

import numpy as np


SEED = 8264880
GAMES = 600
REPLICATES = 8
TURN = 5
SCORE = {"p1": 1.0, "p2": 0.0, "": 0.5}


def rng(*key):
    return np.random.default_rng(np.random.SeedSequence(SEED, spawn_key=key))


def recount(records_path, verdict_path):
    with gzip.open(records_path, "rt") as stream:
        records = [json.loads(line) for line in stream]
    config = records[0]
    assert (config["proposal"], config["seed"], config["games"], config["replicates"]) == (
        "mixed-lookahead", SEED, GAMES, REPLICATES
    )
    assert config["turns"] == [TURN] and config["temperature"] == 0.5
    assert config["device"] == "cpu" and config["leaf_device"] == "cuda"
    assert config["sha256"] == [
        "de82e0dd75b0ca79e35938d4085599ffc37c881cb60ea8985ddea198db5df7a6",
        "ed848b4f3d7d643763c8804894c5d72ea035733e420caa5c8931bb949261a4b3",
    ]
    counts = Counter(row["kind"] for row in records)
    originals = {row["id"]: row for row in records if row["kind"] == "original"}
    roots = {row["game"]: row for row in records if row["kind"] == "root"}
    branches = {
        tuple(map(int, row["id"].split(":"))): row
        for row in records
        if row["kind"] == "continuation"
    }
    assert set(counts) == {"config", "end", "original", "root", "continuation"}
    assert counts["config"] == counts["end"] == 1
    assert counts["original"] == GAMES and set(originals) == set(range(GAMES))
    assert len(roots) == counts["root"] and roots.keys() <= originals.keys()
    assert len(branches) == counts["continuation"]
    assert records[-1] == {"kind": "end", "games": GAMES, "branches": len(branches), "failures": 0}
    assert all(r["terminal"] and not r["truncated"] for r in originals.values())

    effects = []
    changed_roots = changed_draws = fallbacks = multimove_roots = 0
    changed_scores = [Counter(), Counter()]
    for game, original in originals.items():
        root = roots.get(game)
        assert original["missing_turns"] == ([TURN] if root is None else [])
        differences = []
        if root is not None:
            assert root["turn"] == TURN <= original["turn"]
            assert root["proposal_seed"] == rng(4, game, TURN).integers(2**32)
            assert type(root["fallback"]) is bool
            fallbacks += root["fallback"]
            incumbent = root["choices"][0]["action"]
            support = {int(action): prob for action, prob in root["support"].items()}
            assert incumbent in support and all(0 < p <= 1 for p in support.values())
            if root["fallback"] or incumbent == root["raw"]:
                assert len(support) == 1
            multimove_roots += len(support) > 1
            probabilities = np.asarray(list(support.values()))
            assert math.isclose(float(probabilities.sum()), 1.0, abs_tol=1e-12)
            assert len(root["mixed_actions"]) == len(root["opponent_actions"]) == REPLICATES

            for rep, action in enumerate(root["mixed_actions"]):
                draw = rng(7, game, TURN, rep).choice(
                    list(support), p=probabilities / probabilities.sum()
                )
                assert action == draw, (game, rep, action, draw)
                if action == incumbent:
                    continue
                seed = rng(2, game, TURN, rep).integers(0, 65536, size=4).tolist()
                foe = {"side": 1, "action": root["opponent_actions"][rep]}
                scores = []
                for arm, move in enumerate((incumbent, action)):
                    branch = branches.pop((game, TURN, rep, arm))
                    assert branch["terminal"] and not branch["truncated"] and "error" not in branch
                    assert branch["root_seed"] == seed
                    assert branch["root_choices"] == [{"side": 0, "action": move}, foe]
                    changed_scores[arm][branch["winner"]] += 1
                    scores.append(SCORE[branch["winner"]])
                differences.append(scores[1] - scores[0])

        effects.append(sum(differences) / REPLICATES)
        changed_roots += bool(differences)
        changed_draws += len(differences)
    assert not branches and fallbacks / len(roots) <= 0.02
    mean = statistics.mean(effects)
    radius = 1.96 * statistics.stdev(effects) / math.sqrt(GAMES)
    lower, upper = mean - radius, mean + radius
    if mean >= 0.005 and lower > 0:
        decision = "ADVANCE"
    elif upper < 0.005:
        decision = "STOP"
    else:
        decision = "INCONCLUSIVE"

    with open(verdict_path) as stream:
        verdict = json.load(stream)
    assert verdict["decision"] == decision
    audit = verdict["audit"]["by_turn"][str(TURN)]
    assert audit["counts"]["changed_replicates"] == changed_draws
    assert audit["counts"].get("changed_roots", 0) == changed_roots
    assert audit["counts"]["fallbacks"] == fallbacks
    recorded = [audit["alternate_minus_baseline"], *audit["normal_ci95"]]
    assert all(abs(a - b) < 1e-12 for a, b in zip((mean, lower, upper), recorded, strict=True))

    return {
        "records": counts,
        "multimove_roots": multimove_roots,
        "changed_roots": changed_roots,
        "changed_replicates": changed_draws,
        "search_fallbacks": fallbacks,
        "pure_outcomes_on_changed_draws": changed_scores[0],
        "mixed_outcomes_on_changed_draws": changed_scores[1],
        "terminal_score_gain": mean,
        "paired_ci95": [lower, upper],
        "decision": decision,
    }


if __name__ == "__main__":
    print(json.dumps(recount(*sys.argv[1:]), indent=2))
