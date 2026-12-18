"""fp_audit.py must refuse every damaged run that its earlier versions accepted (Codex R65, R65b) or could not see (games lost on the clock)."""
import json

import pytest
from scripts.netv2_ledger.fp_audit import facts, faults


def write(d, *, games=8, clients=4, lines=1, stats=None, idle=(), **change):
    """`change`: field -> value for the last game, in our client's record (`r_...`) or the server's (`b_...`)."""
    d.mkdir()
    (d / "ITERS_OK").write_text("N 400 decisions 400")
    for c in range(clients):
        s = {"decisions": 0 if c in idle else 100, "searched": 90, "changed": 20, "fallbacks": 0, "crashes": 0, "killed": 0, "no_clock": 0, "cut_short": 0, **(stats or {})}
        (d / f"vs-{c}.log").write_text(f"honest search: {s}\n")
    server = [{"roomid": f"b{g}", "pair": g // 2, "game": g % 2, "winner": "honA" if g % 2 else "fpA", "p1": "honA", "p2": "fpA"} for g in range(games)]
    ours = [{"battle": f"b{g}", "player": "honA", "opponent": "fpA", "status": "win" if g % 2 else "loss", "outcome": "win" if g % 2 else "loss", "end": "played"} for g in range(games)]
    for k, v in change.items():
        (ours if k[0] == "r" else server)[-1][k[2:]] = v
    (d / "battles.jsonl").write_text("".join(json.dumps(b) + "\n" for b in server + server[:lines - 1]))
    (d / "results-0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ours))
    return facts(d)


def test_audit(tmp_path):
    good = write(tmp_path / "ref")
    assert faults(write(tmp_path / "same"), good) == []
    off = "our games ended off the board"
    for name, kw, fault in [
            ("few", {"games": 6}, ["games missing"]), ("one", {"clients": 1}, ["clients missing"]), ("crash", {"stats": {"crashes": 1}}, ["crashed decisions"]),
            ("cut", {"stats": {"cut_short": 3}}, []), ("kill", {"stats": {"killed": 3}}, ["hosts killed"]), ("clock", {"stats": {"no_clock": 3}}, ["no reading of the clock"]),
            ("idle", {"idle": [2]}, ["a client decided nothing"]), ("lost", {"r_end": "-message|honA lost due to inactivity."}, [off]), ("slow", {"r_status": "timeout"}, [off]),
            ("idle both", {"r_end": "-message|All players are inactive."}, [off]),
            ("foe", {"r_end": "-message|fpA lost due to inactivity."}, []),
            ("extra", {"lines": 2}, ["games missing", "a game recorded twice", "broken pairs"]), ("twice", {"b_roomid": "b0"}, ["a game recorded twice", "records disagree"]),
            ("room", {"r_battle": "b99"}, ["records disagree"]), ("winner", {"r_outcome": "loss"}, ["records disagree"]), ("player", {"r_player": "honB"}, ["records disagree"]),
            ("pair", {"b_pair": 7}, ["broken pairs"])]:
        assert faults(write(tmp_path / name, **kw), good) == fault, name
    write(tmp_path / "refused")
    with (tmp_path / "refused" / "results-0.jsonl").open("a") as f:
        f.write(json.dumps({"battle": None, "player": "honA", "opponent": "fpB", "status": "no_accept", "outcome": None, "end": None}) + "\n")
    late = facts(tmp_path / "refused")
    assert faults(late, good) == [] and late["not_accepted"] == 1
    (tmp_path / "ref" / "battles.jsonl").write_text("bad battle record\n")
    with pytest.raises(json.JSONDecodeError):
        facts(tmp_path / "ref")
