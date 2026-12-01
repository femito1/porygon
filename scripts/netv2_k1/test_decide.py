import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from decide import pair_tv, verdict


def test_tv_same_and_different_columns():
    assert abs(pair_tv([0.5, 0.5], [0.5, 0.5], ["a", "b"], ["a", "b"])) < 1e-12
    assert abs(pair_tv([1.0, 0.0], [0.5, 0.5], ["a", "b"], ["a", "b"]) - 0.5) < 1e-12
    assert pair_tv([1.0], [1.0], ["a"], ["b"]) == 1.0
    assert abs(pair_tv([0.7, 0.3], [0.3, 0.7], ["x", "y"], ["y", "x"])) < 1e-12


def test_pass_and_kill_and_failed():
    rows = [{"tv": 0.2, "flip": True, "n_private": 2} for _ in range(40)]
    rows += [{"tv": 0.0, "flip": False, "n_private": 2} for _ in range(360)]
    v = verdict(rows, 0)
    assert v["decision"] == "PASS", v
    quiet = [{"tv": 0.0, "flip": False, "n_private": 2} for _ in range(400)]
    assert verdict(quiet, 0)["decision"] == "KILL"
    assert verdict(rows[:10], 0)["decision"] == "FAILED"
    assert verdict(rows, 200)["decision"] == "FAILED"


if __name__ == "__main__":
    test_tv_same_and_different_columns()
    test_pass_and_kill_and_failed()
    print("ok")
