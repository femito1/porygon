"""Decompose the terminal value of early Tera and retaining the option to use it."""

from scripts.netv2_early_turn.early_ko import paired_interval
from scripts.netv2_early_turn.free_entry import SCORE
from scripts.netv2_early_turn.tempo_rescue import root_ko


def audit_option(rows):
    from scripts.netv2_early_turn.pilot import words

    config, *body, end = rows
    assert config["kind"] == "config" and config["tera_option"] and end["kind"] == "end"
    games, reps = config["games"], config["replicates"]
    assert end["games"] == games
    orig, roots, branches = {}, {}, {}
    for row in body:
        if row["kind"] == "root":
            game, turn = row["game"], row["turn"]
            assert game not in roots and 0 <= game < games and 1 <= turn <= 15
            assert row["rescue"]["action"] == row["sampled"] + 16
            assert len(row["opponent"]) == reps and row["sampled"] in range(6, 10)
            roots[game] = row
        else:
            records = {"original": orig, "continuation": branches}[row["kind"]]
            assert row["terminal"] and not row["truncated"] and row["winner"] in SCORE and row["id"] not in records
            records[row["id"]] = row
    assert set(orig) == set(range(games)) and len(branches) == end["continuations"] == 3 * len(roots) * reps
    effects = {name: [0.0] * games for name in ("future_option", "immediate_use", "net_value", "root_ko_reduction",
                                                "early_loss_reduction")}
    sums = [[0, 0, 0] for _ in range(3)]
    tera_used = [0, 0, 0]
    blocked = 0
    for game, root in roots.items():
        turn, raw = root["turn"], root["sampled"]
        assert orig[game]["turn"] >= turn
        totals = [[0.0, 0, 0] for _ in range(3)]
        for rep, foe in enumerate(root["opponent"]):
            outcomes = []
            for arm, action in enumerate((raw, raw + 16, raw)):
                branch = branches.pop(f"{game}:{turn}:{rep}:{arm}")
                assert branch["seed"] == words(config["seed"], 2, game, turn, rep)
                assert branch["choices"] == [{"side": 0, "action": action}, {"side": 1, "action": foe}]
                assert branch["root_traps"] in ([], [1]) and branch["turn"] >= turn
                assert ("restricted_tera_requests" in branch) == (arm == 2)
                used_turn = branch["focal_tera_turn"]
                assert used_turn is None or turn <= used_turn <= branch["turn"]
                if arm == 2:
                    assert used_turn is None
                if arm == 1:
                    assert used_turn == turn
                tera_used[arm] += used_turn is not None
                blocked += branch.get("restricted_tera_requests", 0)
                outcomes.append(branch["root_events"])
                vals = (SCORE[branch["winner"]], root_ko(turn, branch["root_events"]),
                        branch["turn"] < 25 and branch["winner"] == "p2")
                for i, value in enumerate(vals):
                    totals[arm][i] += value
                    sums[arm][i] += value
            # Before either arm can depart from the common forced order, root knockout history agrees.
            assert root_ko(turn, outcomes[0]) == root_ko(turn, outcomes[2])
        allowed, immediate, locked = totals
        for name, difference in {
            "future_option": allowed[0] - locked[0],
            "immediate_use": immediate[0] - locked[0],
            "net_value": immediate[0] - allowed[0],
            "root_ko_reduction": allowed[1] - immediate[1],
            "early_loss_reduction": allowed[2] - immediate[2],
        }.items():
            effects[name][game] = 100 * difference / reps
    assert not branches
    return {"originals": games, "roots": len(roots), "continuations": end["continuations"],
            "blocked_tera_requests": blocked, "tera_used_by_arm": tera_used,
            "arm_totals_score_root_ko_early_loss": sums,
            "percentage_point_effects": {name: paired_interval(values) for name, values in effects.items()}}
