from porygon.v2.spec import FIELD_NUM

from scripts.netv2_early_turn.free_entry import request_stream


def test_a_forced_switch_does_not_desynchronize_future_moves():
    stream = request_stream(1234)
    first, second = "1:5:0:0", "1:5:0:1"
    move = {"field_num": [0] * len(FIELD_NUM)}
    forced = {"field_num": [0] * len(FIELD_NUM)}
    forced["field_num"][FIELD_NUM.index("force_switch")] = 1
    assert stream(first, 0, 5, move).random() == stream(second, 0, 5, move).random()
    first_force = stream(first, 0, 5, forced).random()
    assert stream(first, 0, 5, forced).random() != first_force
    assert stream(first, 0, 6, move).random() == stream(second, 0, 6, move).random()
    assert stream(first, 0, 7, move).random() != stream(second, 1, 7, move).random()
