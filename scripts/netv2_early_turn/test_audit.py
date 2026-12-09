import pytest

from audit import audit, heldout_deltas


def records():
    yield {"kind": "config", "games": 2, "replicates": 1}
    yield {"kind": "root", "game": 0, "turn": 5, "choices": [
        {"side": 0, "action": 0}, {"side": 1, "action": 2}], "alternate": 3}
    terminal = {"terminal": True, "truncated": False, "rejections": 0, "winner": "p2"}
    yield {"kind": "original", "id": 0, "turn": 12, "missing_turns": [10, 15], **terminal}
    yield {"kind": "original", "id": 1, "turn": 4, "missing_turns": [5, 10, 15], **terminal}
    yield {"kind": "continuation", "id": "0:5:0:0", **terminal}
    yield {"kind": "continuation", "id": "0:5:0:1", **terminal, "winner": "p1"}
    yield {"kind": "end", "games": 2, "branches": 2, "failures": 0}


def test_contrast_and_missing_denominator():
    verdict = audit(list(records()))
    assert verdict["by_turn"][5] == {
        "counts": {"contrasts": 1, "ended_before_turn": 1},
        "original_games": 2,
        "alternate_minus_baseline": 1.0,
        "normal_ci95": None,
    }


def test_confirmed_root_trap_retains_terminal_outcome():
    rows = list(records())
    rows[5].update(rejections=1, root_traps=[0])
    verdict = audit(rows)
    assert verdict["root_trap_trajectories"] == verdict["roots_with_traps"] == 1
    assert verdict["by_turn"][5]["alternate_minus_baseline"] == 1.0


def test_lookahead_agreement_contributes_zero_to_primary():
    rows = list(records())
    rows[0].update(proposal="lookahead2", turns=[5])
    rows[1].update(fallback=False)
    rows[2]["missing_turns"] = []
    rows[3].update(turn=6, missing_turns=[])
    rows.insert(2, {**rows[1], "game": 1, "alternate": None, "fallback": True})
    score = audit(rows)["by_turn"][5]
    assert score["eligible_roots"] == 2 and score["fallback_roots"] == 1
    assert score["alternate_minus_baseline"] == 0.5
    assert score["override_only_delta"] == 1.0


def test_headroom_values_use_the_opposite_panel():
    assert heldout_deltas([[0.5, 0.5, 0.5, 0.5], [1, 1, 0, 0], [0, 0, 1, 1]]) == (-0.5, -0.5)
    assert heldout_deltas([[0.5, 0.5, 0.5, 0.5], [1, 1, 1, 1], [0, 0, 0, 0]]) == (0.5, 0.5)


def test_headroom_rejects_an_unpaired_opponent_root_order():
    rows = list(records())
    rows[0].update(proposal="headroom", turns=[5], replicates=2)
    rows[1].update(alternate=None, candidates=[0, 3, 6], opponent_actions=[2, 4])
    rows[2]["missing_turns"] = []
    rows[3]["missing_turns"] = [5]
    rows[4:6] = [
        {**rows[4], "id": f"0:5:{rep}:{arm}", "root_seed": [rep, 0, 0, 0],
         "root_choices": [{"side": 0, "action": candidate}, {"side": 1, "action": opponent}],
         "winner": "p1" if candidate == 3 else "p2"}
        for rep, opponent in enumerate((2, 4)) for arm, candidate in enumerate((0, 3, 6))
    ]
    rows[-1]["branches"] = 6
    assert audit(rows)["by_turn"][5]["alternate_minus_baseline"] == 1.0
    rows[5]["root_choices"][1]["action"] = 4
    with pytest.raises(ValueError, match="unpaired headroom branch"):
        audit(rows)
    rows[5]["root_choices"][1]["action"] = 2
    for row in rows[7:10]:
        row["root_seed"] = [0, 0, 0, 0]
    with pytest.raises(ValueError, match="repeated headroom seed"):
        audit(rows)


@pytest.mark.parametrize("change", [
    lambda rows: rows.pop(4),
    lambda rows: rows.insert(4, rows[4]),
    lambda rows: rows[4].update(truncated=True),
    lambda rows: rows[4].update(error="simulator rejected forced root action"),
    lambda rows: rows[3].update(missing_turns=[5, 10]),
    lambda rows: rows.pop(),
])
def test_reject_incomplete_runs(change):
    rows = list(records())
    change(rows)
    with pytest.raises(ValueError):
        audit(rows)
