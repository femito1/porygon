"""Fixed-n completeness matters when games fail to start or finish."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("audit_fixed_benchmark", Path(__file__).resolve().parents[1] /
                                            "scripts/research/audit_fixed_benchmark.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def row(pair, game, winner="candidate"):
    return dict(roomid=f"battle-{pair}-{game}", pair=pair, game=game, p1="Candidate", p2="Opponent", winner=winner)


def test_complete_swapped_pairs():
    rows = [row(0, 0), row(0, 1, "opponent"), row(1, 0), row(1, 1)]
    rows[1].update(p1="Opponent", p2="Candidate")
    got = module.audit(rows, ["Candidate"], 2)
    assert got["status"] == "COMPLETE"
    assert got["pair_mean"] == 0.75
    assert got["planned_score_missing_outcome_bounds"] == [0.75, 0.75]


def test_counts_entirely_absent_pairs_and_singletons():
    got = module.audit([row(0, 0), row(0, 1), row(1, 0, "opponent")], ["Candidate"], 3)
    assert got["status"] == "INCOMPLETE_OR_INVALID"
    assert got["absent_pair_ids"] == [2]
    assert got["incomplete_pair_ids"] == [1]
    assert got["missing_games"] == 3
    assert got["planned_score_missing_outcome_bounds"] == [2 / 6, 5 / 6]


def test_duplicate_cannot_replace_missing_leg():
    got = module.audit([row(0, 0), row(0, 0), row(1, 0), row(1, 1)], ["Candidate"], 2)
    assert got["status"] != "COMPLETE"
    assert any("duplicate" in error for error in got["errors"])
    assert got["complete_pairs"] == 1


def test_invalid_winner_and_action_index_rejected():
    bad_game = row(0, 0)
    bad_game["game"] = 2
    got = module.audit([row(0, 1, "stranger"), bad_game], ["Candidate"], 2)
    assert len(got["errors"]) == 2
    assert got["completed_games"] == 0
