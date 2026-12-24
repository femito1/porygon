import math

from scripts.netv2_robust.screen import difference, estimate, pick


def test_robust():
    menu = {"2": .6, "4": .4}
    q = {"2": [.4, .6, .1], "4": [.6, .5, .9]}
    assert pick(menu, q, 0) == pick(menu, q, .125) == "4"
    assert pick(menu, q, .25) == pick(menu, q, .5) == "2"
    assert pick(menu, {"2": q["2"], "4": [.42, .62, 0]}, .5) == "4"
    assert difference({}, "2", "2") == 0
    assert difference({}, "2", "4") is None
    row = {"k": [0, 1, 4, 5], "won": {"2": [0, 1, 0, .5], "4": [1, 0, 1, .5]}}
    assert difference(row, "2", "4") == 50
    d, se = estimate([0, 100], [1, 3])
    assert d == 25 and math.isclose(se, 12.5)
