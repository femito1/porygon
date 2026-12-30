"""scripts/netv2_arena/late.py: a game's shortfall split at turn 9, and WHERE2.md's rule at its edges."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "netv2_arena"))
import late  # noqa: E402


def test_the_split(tmp_path):
    rows = [{"turn": 1, "v": .6}, {"turn": 8, "v": .7}, {"turn": 9, "v": .5}, {"turn": 12, "v": .8}]
    f = tmp_path / "g.jsonl"
    f.write_text("\n".join(json.dumps({"rows": r, "won": w}) for r, w in ((rows, 0), (rows, 1), (rows, .5), ([], 1))))
    lost, won = late.shortfalls([str(f)])  # .6 -> .7 -> .5 before turn 9, .5 -> .8 -> result after it
    assert lost == pytest.approx((.1, .5)) and won == pytest.approx((.1, -.5))
    assert sum(lost) == pytest.approx(.6 - 0) and sum(won) == pytest.approx(.6 - 1)


@pytest.mark.parametrize("d, says", [((5.6, 3., 8.), "PERSISTS"), ((2., .1, 4.), "PERSISTS"), ((1.9, .5, 3.), "GONE"), ((3., -.1, 6.), "GONE"), ((-4., -6., -2.), "GONE")])
def test_the_rule(d, says):
    assert late.decide(d) == says


def test_the_difference():
    m, lo, hi = late.difference([.1, .3] * 50, [0., .2] * 50)
    assert m == pytest.approx(10) and lo < 10 < hi and hi - m == pytest.approx(m - lo)
