"""Independently recount the registered free-entry contrast from terminal rows."""

from collections import Counter, defaultdict
import gzip
import json
import math
import statistics
import sys

import numpy as np


def recount(path, verdict_path):
    with gzip.open(path, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    config = rows[0]
    assert (config["seed"], config["games"], config["replicates"], config["hp_limit"]) == (8264884, 240, 8, 0.35)
    assert config["sha256"] == [
        "de82e0dd75b0ca79e35938d4085599ffc37c881cb60ea8985ddea198db5df7a6",
        "ed848b4f3d7d643763c8804894c5d72ea035733e420caa5c8931bb949261a4b3",
    ]
    screens = defaultdict(list)
    trajectories = {}
    for row in rows[1:-1]:
        if row["kind"] == "screen":
            screens[row["game"]].append(row)
        else:
            key = (row["kind"], row["id"])
            assert key not in trajectories and row["terminal"] and not row["truncated"]
            trajectories[key] = row

    effects = []
    selected = Counter()
    traps = Counter()
    outcomes = [Counter(), Counter()]
    replacement = Counter()
    score = {"p1": 1, "": 0.5, "p2": 0}
    for game in range(240):
        original = trajectories.pop(("original", game))
        choices = screens.get(game, [])
        assert all(row["turn"] in (5, 10, 15) and row["turn"] <= original["turn"] for row in choices)
        assert [row["turn"] for row in choices] == sorted({row["turn"] for row in choices})
        qualifying = [
            row for row in choices
            if row["hp"] <= 0.35 and row["stay"] in (6, 7, 8, 9) and row["switch"] is not None
        ]
        assert [row for row in choices if "opponent" in row] == qualifying
        if not qualifying:
            effects.append(0)
            continue
        root, = qualifying
        assert root == choices[-1]
        turn = root["turn"]
        selected[turn] += 1
        samples = []
        assert len(root["opponent"]) == 8
        for rep, foe in enumerate(root["opponent"]):
            seed = np.random.default_rng(np.random.SeedSequence(8264884, spawn_key=(2, game, turn, rep)))
            expected_seed = seed.integers(0, 65536, size=4).tolist()
            pair_scores = []
            for arm, action in enumerate((root["stay"], root["switch"])):
                result = trajectories.pop(("continuation", f"{game}:{turn}:{rep}:{arm}"))
                assert result["root_seed"] == expected_seed
                assert result["root_choices"] == [{"side": 0, "action": action}, {"side": 1, "action": foe}]
                assert result["replacement"] == (None if arm else root["switch"])
                if arm == 0:
                    replacement[result["replacement_status"]] += 1
                traps[arm] += bool(result["root_traps"])
                pair_scores.append(score[result["winner"]])
                outcomes[arm][result["winner"]] += 1
            samples.append(pair_scores[0] - pair_scores[1])
        effects.append(sum(samples) / 8)
    assert not trajectories
    assert all(game in range(240) for game in screens)
    assert rows[-1] == {"kind": "end", "games": 240, "continuations": 16 * sum(selected.values())}
    mean = sum(effects) / 240
    radius = 1.96 * statistics.stdev(effects) / math.sqrt(240)
    bounds = [mean - radius, mean + radius]
    decision = "UNRESOLVED"
    if mean >= 0.0075 and bounds[0] > 0:
        decision = "ADVANCE_STAY"
    if mean <= -0.0075 and bounds[1] < 0:
        decision = "ADVANCE_SWITCH"

    with open(verdict_path) as stream:
        verdict = json.load(stream)
    assert verdict["decision"] == decision
    audit = verdict["audit"]
    assert audit["selected_roots"] == sum(selected.values())
    assert audit["replacement"] == replacement and audit["root_traps"] == sum(traps.values())
    measured = audit["stay_minus_switch"]
    assert all(abs(x - y) < 1e-12 for x, y in zip((mean, *bounds), (measured["estimate"], *measured["ci95"])))
    return {"decision": decision, "stay_minus_switch": mean, "ci95": bounds,
            "selected_by_turn": selected, "replacement": replacement,
            "traps_by_arm": traps, "terminal_outcomes": outcomes}


if __name__ == "__main__":
    print(json.dumps(recount(*sys.argv[1:]), indent=2))
