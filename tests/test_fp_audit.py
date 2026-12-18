"""fp_audit.py must refuse every damaged run that its earlier versions accepted (Codex R65, R65b, R68) or could not see (games lost on the clock)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest
from scripts.netv2_ledger import fp_replay
from scripts.netv2_ledger.fp_audit import facts, incomplete
from scripts.netv2_ledger.fp_audit import faults as faults_of


def team(pair, which):
    return [{"name": f"{mon}{pair}{which}", "level": 80, "moves": ["surf"], "ability": "Torrent", "item": "Leftovers", "teraType": "Water"} for mon in ("lead", "back")]


def faults(a, b):
    return faults_of(a, b, 200)


def write(d, *, games=200, clients=4, lines=1, stats=None, idle=(), **change):
    """`change`: field -> value for the last game, in our client's record (`r_...`) or the server's (`b_...`)."""
    d.mkdir()
    (d / "ITERS_OK").write_text("N 400 decisions 400")
    for c in range(clients):
        s = {"decisions": 0 if c in idle else 100, "searched": 90, "changed": 20, "fallbacks": 0, "crashes": 0, "killed": 0, "skipped": 0, "no_clock": 0, "cut_short": 0, **(stats or {})}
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
            ("few", {"games": 198}, ["games missing", "other pairs", "other teams than the reference"]), ("one", {"clients": 1}, ["clients missing"]), ("crash", {"stats": {"crashes": 1}}, ["crashed decisions"]),
            ("cut", {"stats": {"cut_short": 3}}, []), ("kill", {"stats": {"killed": 3}}, ["decisions without a search"]), ("skip", {"stats": {"skipped": 2, "killed": 1}}, ["decisions without a search"]), ("clock", {"stats": {"no_clock": 3}}, ["no reading of the clock"]),
            ("idle", {"idle": [2]}, ["a client decided nothing"]), ("lost", {"r_end": "-message|honA lost due to inactivity."}, []), ("slow", {"r_status": "timeout"}, []),
            ("idle both", {"r_end": "-message|All players are inactive."}, []),
            ("foe", {"r_end": "-message|fpA lost due to inactivity."}, []),
            ("extra", {"lines": 2}, ["games missing", "a game recorded twice", "broken pairs"]), ("twice", {"b_roomid": "b0"}, ["a game recorded twice", "records disagree"]),
            ("room", {"r_battle": "b999"}, ["records disagree"]), ("winner", {"r_outcome": "loss"}, ["records disagree"]), ("player", {"r_player": "honB"}, ["records disagree"]),
            ("pair", {"b_pair": 700}, ["broken pairs", "other pairs", "teams not swapped", "other teams than the reference"]),
            ("lead", {"b_p2team": team(99, 0)[::-1]}, ["teams not swapped", "other teams than the reference"]),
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


def test_both_arms_equally_damaged_and_an_idle_client_hidden_by_a_later_one(tmp_path):
    runs = [tmp_path / "a", tmp_path / "b"]
    for run in runs:
        write(run)
        (run / "results-0.jsonl").write_text((run / "results-0.jsonl").read_text().split("\n")[0] + "\n")  # our record of one game out of 200
    a, b = map(facts, runs)
    assert faults(a, b) == ["games missing"] and incomplete(a, 200) == ["games missing"]
    short = [write(tmp_path / n, games=100) for n in "cd"]
    assert faults(*short) == ["games missing", "other pairs"]
    write(tmp_path / "e", idle=[1])
    (tmp_path / "e" / "vs-1-0.log").write_text("honest search: {'decisions': 5}\n")
    assert faults(facts(tmp_path / "e"), write(tmp_path / "ref")) == ["a client decided nothing"]


def test_a_pilot_may_lose_one_game_to_the_clock(tmp_path):
    good = write(tmp_path / "ref", games=24)
    run = tmp_path / "run"
    write(run, games=24)
    games = [json.loads(x) for x in (run / "results-0.jsonl").read_text().splitlines()]
    for n, want in ((1, []), (2, ["Foul Play's games ended off the board"])):
        games[n]["end"] = "-message|fpA lost due to inactivity."
        (run / "results-0.jsonl").write_text("".join(json.dumps(g) + "\n" for g in games))
        if n == 2:
            games[0]["end"] = games[1]["end"]
            (run / "results-0.jsonl").write_text("".join(json.dumps(g) + "\n" for g in games))
        assert faults_of(facts(run), good, 24) == want


def replay(tmp_path, monkeypatch):
    monkeypatch.setattr(fp_replay, "GAMES", 200)
    for job, (seed, order) in fp_replay.JOBS.items():
        for arm in order:
            run = tmp_path / job / arm / f"foulplay-net-20261219-{order.index(arm)}00000-1-200000"
            run.parent.mkdir(parents=True)
            write(run)
            (run / "manifest.txt").write_text(f'args: net.pt 504 --gen 9 --seed {seed} --k 12 --fp-iters 200000 --deep {{"worlds": 64, "seconds": 30, {fp_replay.CUT[arm]}}}')
            games, ours = ([json.loads(x) for x in (run / f).read_text().splitlines()] for f in ("battles.jsonl", "results-0.jsonl"))
            for b in games:
                b["p1team"][0]["item"] = b["p2team"][0]["item"] = job  # other teams in the other job
            if arm == "free":
                for b, r in zip(games[:40:2], ours[:40:2]):  # FREE also wins the first game of 20 of the 100 pairs
                    b["winner"], r["status"], r["outcome"] = "honA", "win", "win"
            (run / "battles.jsonl").write_text("".join(json.dumps(b) + "\n" for b in games))
            (run / "results-0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ours))
    return tmp_path


def test_the_replay_pools_the_pairs_of_both_jobs(tmp_path, monkeypatch, capsys):
    assert fp_replay.main(replay(tmp_path, monkeypatch)) == 0
    out = capsys.readouterr().out
    assert "free: 60.00" in out and "mix: 50.00" in out and "FREE minus MIX: +10.00" in out and "over 200 pairs" in out


def damage(runs, how):
    one, two = runs / "one", runs / "two"
    if how == "a client did not report":
        next(two.glob("mix/*/vs-0-0.log")).write_text("")
    elif how == "both jobs played the same teams":
        for arm in ("free", "mix"):
            f = next(two.glob(f"{arm}/*/battles.jsonl"))
            f.write_text(f.read_text().replace('"two"', '"one"'))
    elif how == "arms in the other order":
        for arm in ("free", "mix"):
            run = next(two.glob(f"{arm}/*"))
            run.rename(run.with_name(run.name.replace("-000000-", "-200000-")))
    elif how.endswith("--seed 8274970 "):
        f = next(two.glob("free/*/manifest.txt"))
        f.write_text(f.read_text().replace("8274970", "8274960"))
    elif how.startswith("mix: not"):
        f = next(one.glob("mix/*/manifest.txt"))
        f.write_text(f.read_text().replace("0.01", "0.0"))


@pytest.mark.parametrize("how", ["a client did not report", "both jobs played the same teams", "arms in the other order", "free: not --seed 8274970 ", 'mix: not "min_prob": 0.01'])
def test_the_replay_shows_no_result_of_an_unfit_pair_of_jobs(tmp_path, monkeypatch, capsys, how):
    runs = replay(tmp_path, monkeypatch)
    damage(runs, how)
    assert fp_replay.main(runs) == 1
    out = capsys.readouterr().out
    assert how in out and "NOT FIT: no score" in out and "FREE minus MIX" not in out and "60.00" not in out


def test_the_launcher_and_the_scorer_hold_the_same_jobs():
    text = (Path(fp_replay.__file__).parent / "fp_replay_run.sh").read_text()
    for job, (seed, order) in fp_replay.JOBS.items():
        assert f'{job}) SEED={seed} ORDER="{" ".join(order)}" ;;' in text
    assert f"N={fp_replay.GAMES};" in text


@pytest.mark.parametrize("lines,code", [((0, 1, 0, 1), 0), ((0, 1, 1), 1), ((), 1), ((0, 0, 1, 1), 0), ((0, 0, 0, 1), 1)])
def test_every_state_is_logged_twice(tmp_path, lines, code):
    log = tmp_path / "fp0.log"
    log.write_text("Sampling 2 battles at 1000ms each\n" + "".join(f"Iterations {i}: 200000\n" for i in lines) + "Choice: surf\n")
    check = Path(fp_replay.__file__).parents[1] / "wsp/fpcal/fp_iters_check.py"
    assert subprocess.run([sys.executable, "-I", check, "200000", log], capture_output=True).returncode == code
