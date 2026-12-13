import pytest

from scripts.netv2_early_turn.early_ko import early_events


@pytest.mark.parametrize(
    "order,before_damage,damage_source,expected",
    [
        ("move 1", "", "", [2]),
        ("move 1 terastallize", "", "", [2]),
        ("switch 2", "", "", []),
        ("move 1", "|move|p1a: Focal|Surf|p2a: Foe\n", "", []),
        ("move 1", "|cant|p1a: Focal|par\n", "", []),
        ("move 1", "", "|[from] brn", []),
        ("move 1", "", "|[from] ability: Rough Skin", []),
    ],
)
def test_direct_ko_before_attempt(order, before_damage, damage_source, expected):
    stream = [
        "|turn|2",
        '|request|{"active":[{}]}',
        f"{before_damage}|move|p2a: Foe|Surf|p1a: Focal\n"
        f"|-damage|p1a: Focal|0 fnt{damage_source}\n|faint|p1a: Focal",
        '|request|{"forceSwitch":[true]}',
        "|turn|16\n|faint|p2a: Foe",
    ]
    _, events, first_faint = early_events(stream, [{"chunk": 1, "choice": order}], "p1")
    assert events == expected
    assert first_faint == {"turn": 2, "side": "p1"}
