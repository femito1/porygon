"""fp_audit.py must refuse every damaged run that its earlier versions accepted (Codex R65, R65b) or could not see (games lost on the clock)."""
import json

import pytest
from scripts.netv2_ledger.fp_audit import facts, faults
from scripts.netv2_ledger.fp_replay import main


def team(pair, which):
    return [{"name": f"mon{pair}{which}", "level": 80, "moves": ["surf"], "ability": "Torrent", "item": "Leftovers", "teraType": "Water"}]


def write(d, *, games=200, clients=4, lines=1, stats=None, idle=(), **change):
    """`change`: field -> value for the last game, in our client's record (`r_...`) or the server's (`b_...`)."""
    d.mkdir()
    (d / "ITERS_OK").write_text("N 400 decisions 400")
    for c in range(clients):
        s = {"decisions": 0 if c in idle else 100, "searched": 90, "changed": 20, "fallbacks": 0, "crashes": 0, "killed": 0, "no_clock": 0, "cut_short": 0, **(stats or {})}
        (d / f"vs-0-{c}.log").write_text(f"honest search: {s}\n")
    server = [{"roomid": f"b{g}", "pair": g // 2, "game": g % 2, "winner": "honA" if g % 2 else "fpA", "p1": "honA", "p2": "fpA", "p1team": team(g // 2, g % 2), "p2team": team(g // 2, 1 - g % 2)} for g in range(games)]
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
            ("few", {"games": 198}, ["games missing", "other teams than the reference"]), ("one", {"clients": 1}, ["clients missing"]), ("crash", {"stats": {"crashes": 1}}, ["crashed decisions"]),
            ("cut", {"stats": {"cut_short": 3}}, []), ("kill", {"stats": {"killed": 3}}, ["hosts killed"]), ("clock", {"stats": {"no_clock": 3}}, ["no reading of the clock"]),
            ("idle", {"idle": [2]}, ["a client decided nothing"]), ("lost", {"r_end": "-message|honA lost due to inactivity."}, []), ("slow", {"r_status": "timeout"}, []),
            ("idle both", {"r_end": "-message|All players are inactive."}, []),
            ("foe", {"r_end": "-message|fpA lost due to inactivity."}, []),
            ("extra", {"lines": 2}, ["games missing", "a game recorded twice", "broken pairs"]), ("twice", {"b_roomid": "b0"}, ["a game recorded twice", "records disagree"]),
            ("room", {"r_battle": "b999"}, ["records disagree"]), ("winner", {"r_outcome": "loss"}, ["records disagree"]), ("player", {"r_player": "honB"}, ["records disagree"]),
            ("pair", {"b_pair": 700}, ["broken pairs", "other pairs", "teams not swapped", "other teams than the reference"]),
            ("unswapped", {"b_p1team": team(99, 0), "b_p2team": team(99, 1)}, ["teams not swapped", "other teams than the reference"])]:
        assert faults(write(tmp_path / name, **kw), good) == fault, name
    for who, fault in (("honA", off), ("fpA", "Foul Play's games ended off the board")):
        run = tmp_path / f"clock-{who}"
        write(run)
        games = [json.loads(x) for x in (run / "results-0.jsonl").read_text().splitlines()]
        for n, want in ((2, []), (3, [fault])):
            for g in games[:n]:
                g["end"] = f"-message|{who} lost due to inactivity."
            (run / "results-0.jsonl").write_text("".join(json.dumps(g) + "\n" for g in games))
            assert faults(facts(run), good) == want
    (tmp_path / "same" / "vs-1-0.log").write_text("honest search: {'decisions': 0}\n")  # a make-up round in which nobody accepted
    assert faults(facts(tmp_path / "same"), good) == []
    write(tmp_path / "refused")
    with (tmp_path / "refused" / "results-0.jsonl").open("a") as f:
        f.write(json.dumps({"battle": None, "player": "honA", "opponent": "fpB", "status": "no_accept", "outcome": None, "end": None}) + "\n")
    late = facts(tmp_path / "refused")
    assert faults(late, good) == [] and late["not_accepted"] == 1
    (tmp_path / "ref" / "battles.jsonl").write_text("bad battle record\n")
    with pytest.raises(json.JSONDecodeError):
        facts(tmp_path / "ref")


def test_the_replay_pools_the_pairs_of_both_jobs_and_scores_no_unfit_run(tmp_path, capsys):
    jobs = [tmp_path / "one", tmp_path / "two"]
    for job in jobs:
        for arm in ("free", "mix"):
            (job / arm).mkdir(parents=True)
            write(job / arm / "foulplay-1")
        games = [json.loads(x) for x in (job / "free/foulplay-1/battles.jsonl").read_text().splitlines()]
        ours = [json.loads(x) for x in (job / "free/foulplay-1/results-0.jsonl").read_text().splitlines()]
        for b, r in zip(games[:40:2], ours[:40:2]):  # FREE also wins the first game of 20 of the 100 pairs
            b["winner"], r["status"], r["outcome"] = "honA", "win", "win"
        (job / "free/foulplay-1/battles.jsonl").write_text("".join(json.dumps(b) + "\n" for b in games))
        (job / "free/foulplay-1/results-0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ours))
    assert main(jobs) == 0
    out = capsys.readouterr().out
    assert "free: 60.00" in out and "mix: 50.00" in out and "FREE minus MIX: +10.00" in out and "over 200 pairs" in out
    (jobs[1] / "mix/foulplay-1/vs-0-0.log").write_text("")
    assert main(jobs) == 1 and "NOT FIT: no score" in capsys.readouterr().out
