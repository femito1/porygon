"""The trend of the main line's raw strength (scripts/netv2_trend)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.netv2_trend.score import line, report  # noqa: E402

STEPS = [6_787_500_000 + 43_000_000 * i for i in range(16)]


def made(slope, rng, jump=0.0):
    """16 networks whose real strength grows by `slope` points per 100M, each with a jump of its own"""
    p = [.5 + (slope * (t - STEPS[0]) / 1e8 + rng.normal(0, jump)) / 100 for t in STEPS]
    return {o: np.array([rng.binomial(4, q, 3200) / 4 for q in p]) for o in ("SIGHT", "P3")}


def test_a_line_is_found_exactly():
    b, se = line([0, 1, 2, 3], [1, 3, 5, 7])
    assert abs(b - 2) < 1e-12 and se < 1e-12


def test_the_words():
    rng = np.random.default_rng(4)
    assert report(STEPS, made(1.0, rng), draws=50).startswith("RISING\n") and report(STEPS, made(-1.0, rng), draws=50).startswith("FALLING\n")


def test_no_trend_is_called_one_as_often_as_it_may():
    """also when the saved networks differ from each other by more than the games' noise"""
    rng = np.random.default_rng(5)
    said = [report(STEPS, made(0.0, rng, 1.0), draws=2).split("\n")[0] for _ in range(300)]
    assert .02 < sum(x != "NO TREND SHOWN" for x in said) / 300 < .09
