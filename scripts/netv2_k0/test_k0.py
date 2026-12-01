"""K0 rules. No engine and no network."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from k0_decide import (
    CLASSES, argmax_action, average_q, classify, pick_turn, pool_call, report, wr_frozen_values,
)


def test_pick_is_closest_to_turn_8():
    rows = [
        {"idx": 1, "turn": 1, "n_legal": 4},
        {"idx": 9, "turn": 20, "n_legal": 4},
        {"idx": 4, "turn": 7, "n_legal": 4},
        {"idx": 3, "turn": 9, "n_legal": 4},
        {"idx": 2, "turn": 8, "n_legal": 1},
    ]
    got = pick_turn(rows)
    assert got["idx"] == 3, got
    tie = [{"idx": 5, "turn": 8, "n_legal": 2}, {"idx": 3, "turn": 8, "n_legal": 3}]
    assert pick_turn(tie)["idx"] == 3


def test_classes():
    assert classify(0.5, 0.5, 0.5, 0.5) == "uncertainty"
    assert classify(0.50, 0.50, 0.50, 0.40) == "aligned"
    assert classify(0.40, 0.50, 0.49, 0.48) == "policy"
    assert classify(0.40, 0.45, 0.50, 0.48) == "leaf"
    assert classify(0.40, 0.45, 0.46, 0.50) == "opponent"
    # a tie between the policy and the leaf goes to the policy, and it is lost equity
    assert classify(0.40, 0.50, 0.50, 0.41) == "policy"
    # the boundary stays unlost; a spread at the boundary is uncertainty
    assert classify(0.40, 0.42, 0.40, 0.40) == "uncertainty"
    assert classify(0.40, 0.42, 0.40, 0.30) == "aligned"
    assert classify(0.40, 0.42 + 1e-9, 0.40, 0.40) == "policy"


def test_pool_and_report():
    text = "\n".join(f"upd {i} wr_frozen {0.80 if i < 5 else '-'}" for i in range(3))
    text += "\n" + "\n".join(f"upd {i} wr_frozen 0.71" for i in range(20))
    vals = wr_frozen_values(text)
    assert len(vals) == 23
    assert pool_call(vals[:19]) is None
    label, mean = pool_call(vals)
    assert label == "TRIVIAL" and abs(mean - 0.71) < 1e-12
    low = pool_call([0.69] * 20)
    assert low[0] == "NOT-TRIVIAL"
    counts = {name: 0 for name in CLASSES}
    counts["policy"] = 200
    bad = report(200, 0, counts, None)
    assert bad["decision"] == "FAILED"
    good = report(200, 10, counts, ("TRIVIAL", 0.71))
    assert good["decision"] == "REPORT" and good["lost"] == 200
    short = report(199, 0, {**counts, "policy": 199}, ("TRIVIAL", 0.71))
    assert short["decision"] == "FAILED"


def test_ties_take_the_smallest_index():
    assert argmax_action([4, 1, 3], [0.2, 0.2, 0.1]) == 1
    actions, q = average_q([([0, 2, 4], [0.1, 0.3, 0.5]), ([4, 2, 9], [0.7, 0.1, 0.0])])
    assert actions == [2, 4]
    assert abs(q[0] - 0.2) < 1e-12 and abs(q[1] - 0.6) < 1e-12
    assert argmax_action(actions, q) == 4


def test_runner_does_not_read_the_result():
    src = pathlib.Path(__file__).with_name("k0_run.py").read_text()
    assert '["result"]' not in src
    assert "final length" not in src or "not" in src


if __name__ == "__main__":
    test_pick_is_closest_to_turn_8()
    test_classes()
    test_ties_take_the_smallest_index()
    test_pool_and_report()
    test_runner_does_not_read_the_result()
    print("ok")
