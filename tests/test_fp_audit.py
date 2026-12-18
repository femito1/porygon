"""fp_audit.py must refuse every damaged run that its earlier versions accepted (Codex R65, R65b, R68, R69) or could not see (games lost on the clock)."""
import os
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
from scripts.netv2_ledger import fp_replay
from scripts.netv2_ledger.fp_audit import facts, incomplete
from scripts.netv2_ledger.fp_audit import faults as faults_of


def team(pair, which):
    return [{"name": f"{mon}{pair}{which}", "level": 80, "moves": ["surf"], "ability": "Torrent", "item": "Leftovers", "teraType": "Water", "nature": "Serious"} for mon in ("lead", "back")]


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
            ("stranger", {"b_winner": "honStranger", "r_status": "loss", "r_outcome": "loss"}, ["records disagree"]), ("seats", {"r_player": "fpA", "r_opponent": "honA", "r_outcome": "loss"}, ["records disagree"]),
            ("nature", {"b_p1team": [{**m, "nature": "Timid"} for m in team(99, 1)]}, ["teams not swapped", "other teams than the reference"]),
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


LIST = "00  code/a.py\n"
SHA = hashlib.sha256(LIST.encode()).hexdigest()


def replay(tmp_path, monkeypatch):
    monkeypatch.setattr(fp_replay, "GAMES", 200)
    for job, (seed, order) in fp_replay.JOBS.items():
        for arm in order:
            run = tmp_path / "runs" / job / arm / f"foulplay-net-20261219-{order.index(arm)}00000-1-200000"
            run.parent.mkdir(parents=True)
            (run.parents[1] / "STATUS").write_text("2026-12-19T00:00:00Z started\n2026-12-20T00:00:00Z COMPLETE\n")
            for moment in ("start", "end"):
                (run.parents[1] / f"{moment}.sha256").write_text(LIST)
            write(run)
            (run / "manifest.txt").write_text("kind: x\n" + fp_replay.ARGS.format(tmp_path.resolve(), 200, seed, fp_replay.CUT[arm]) + "fp-parallelism 1)\n")
            games, ours = ([json.loads(x) for x in (run / f).read_text().splitlines()] for f in ("battles.jsonl", "results-0.jsonl"))
            for b in games:
                b["p1team"][0]["item"] = b["p2team"][0]["item"] = job  # other teams in the other job
            if arm == "free":
                for b, r in zip(games[:40:2], ours[:40:2]):  # FREE also wins the first game of 20 of the 100 pairs
                    b["winner"], r["status"], r["outcome"] = "honA", "win", "win"
            (run / "battles.jsonl").write_text("".join(json.dumps(b) + "\n" for b in games))
            (run / "results-0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ours))
    return tmp_path / "runs"


def test_the_replay_pools_the_pairs_of_both_jobs(tmp_path, monkeypatch, capsys):
    assert fp_replay.main(replay(tmp_path, monkeypatch), SHA) == 0
    out = capsys.readouterr().out
    assert "free: 60.00" in out and "mix: 50.00" in out and "FREE minus MIX: +10.00" in out and "over 200 pairs" in out


OTHER = {"--seed 8274960": "--seed 8274970", "0.01": "0.0", '"worlds": 64': '"worlds": 640', '"seconds": 30': '"seconds": 300', "--gen 9": "--gen 4", "/net.pt": "/other.pt", "--k 12": "--k 1"}


def damage(runs, how):
    one, two = runs / "one", runs / "two"
    if how == "a client did not report":
        next(two.glob("mix/*/vs-0-0.log")).write_text("")
    elif how == "the job did not end with COMPLETE":
        (two / "STATUS").write_text("2026-12-20T00:00:00Z COMPLETE\n2026-12-20T00:00:00Z FAILED registration: files changed\n")
    elif how == "99 pairs of teams in both jobs":
        for arm in ("free", "mix"):
            f = next(two.glob(f"{arm}/*/battles.jsonl"))
            f.write_text("".join(line.replace('"two"', '"one"') if i > 1 else line for i, line in enumerate(f.read_text().splitlines(True))))
    elif how == "not the registered files at the start":  # the job compared its files with another list than the committed one
        for moment in ("start", "end"):
            (two / f"{moment}.sha256").write_text(LIST.replace("00", "01"))
    elif how == "not the registered files at the end":
        (two / "end.sha256").unlink()
    elif how == "arms in the other order":
        for arm in ("free", "mix"):
            run = next(two.glob(f"{arm}/*"))
            run.rename(run.with_name(run.name.replace("-000000-", "-200000-")))
    elif how in OTHER:
        f = next(one.glob("mix/*/manifest.txt"))
        assert how in f.read_text()
        f.write_text(f.read_text().replace(how, OTHER[how]))


@pytest.mark.parametrize("how", ["a client did not report", "99 pairs of teams in both jobs", "arms in the other order", "the job did not end with COMPLETE", "not the registered files at the start", "not the registered files at the end", *OTHER])
def test_the_replay_shows_no_result_of_an_unfit_pair_of_jobs(tmp_path, monkeypatch, capsys, how):
    runs = replay(tmp_path, monkeypatch)
    damage(runs, how)
    assert fp_replay.main(runs, SHA) == 1
    out = capsys.readouterr().out
    assert ("mix: other settings" if how in OTHER else how) in out and "NOT FIT: no score" in out and "FREE minus MIX" not in out and "60.00" not in out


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


def iterations(tmp_path, text, *flags):
    log = tmp_path / "fp0.log"
    log.write_text(text)
    check = Path(fp_replay.__file__).parents[1] / "wsp/fpcal/fp_iters_check.py"
    return subprocess.run([sys.executable, "-I", check, *flags, "200000", log], capture_output=True, text=True)


@pytest.mark.parametrize("ms,count,code", [(1000, 200000, 0), (500, 100000, 0), (1000, 100000, 1), (500, 200000, 1), (250, 50000, 1)])
def test_the_iterations_are_those_of_the_time_asked_for(tmp_path, ms, count, code):
    assert iterations(tmp_path, f"Sampling 1 battles at {ms}ms each\n" + f"Iterations 0: {count}\n" * 2 + "Choice: surf\n").returncode == code


def test_a_decision_cut_off_by_a_restart_is_checked_too(tmp_path):
    start, end = "Sampling 1 battles at 1000ms each\n", "Iterations 0: 200000\nIterations 0: 200000\nChoice: surf\n"
    for first, code in ((200000, 0), (100000, 1)):
        done = iterations(tmp_path, f"{start}Iterations 0: {first}\nrestarting\n{start}{end}")
        assert done.returncode == code and "cut off 1" in done.stdout


def test_the_last_block_is_judged_once_nothing_runs(tmp_path):
    start, end = "Sampling 1 battles at 1000ms each\n", "Iterations 0: 200000\nIterations 0: 200000\nChoice: surf\n"
    wrong = f"{start}{end}{start}Iterations 0: 100000\n"
    assert iterations(tmp_path, wrong).returncode == 0 and iterations(tmp_path, wrong, "--final").returncode == 1  # still searching, and stopped
    assert iterations(tmp_path, wrong + "ended with 17\nrestarting\n").returncode == 1
    done = iterations(tmp_path, f"{start}{end}restarting\n{start}Iterations 0: 200000\n", "--final")
    assert done.returncode == 0 and "restarts 1" in done.stdout and "cut off 1" in done.stdout


def function(name):
    text = (Path(fp_replay.__file__).parent / "fp9_deep.sbatch").read_text()
    return text[(at := text.index(f"\n{name}() {{") + 1):text.index("\n}\n", at) + 3]


def lane():
    """The lines of fp9_deep.sbatch that keep one Foul Play instance running."""
    text = (Path(fp_replay.__file__).parent / "fp9_deep.sbatch").read_text()
    return function("reap") + text[text.index('  (cd "$FP" && while true'):text.index("  LOOPS+=($!)\ndone")]


def test_an_instance_that_fails_is_started_again(tmp_path):
    (tmp_path / "bin").mkdir()
    for name, text in (("python", "#!/bin/bash\necho run; exit 17\n"), ("sleep", "#!/bin/bash\n[ $(grep -c restarting fp0.log) -lt 3 ] || kill $PPID\n")):
        (tmp_path / "bin" / name).write_text(text)
        (tmp_path / "bin" / name).chmod(0o755)
    script = f"set -euo pipefail; PATH={tmp_path}/bin:$PATH FP={tmp_path} FP_VENV=. LOGS={tmp_path} i=0 PORT=1 SLURM_JOB_ID=1 FP_PYTHONPATH= WRAP=w FP_ITERS=1 FORMAT=f FP_PAR=1\n{lane()}\nwait $! || true"
    subprocess.run(["bash", "-c", script], timeout=20, check=True)
    assert (tmp_path / "fp0.log").read_text() == "run\nended with 17\nrestarting\n" * 3


def test_a_worker_that_outlives_its_killed_parent_writes_nothing_after_the_restart(tmp_path):
    job = f"7{os.getpid()}"
    (tmp_path / "run.py").write_text("import os, signal, time\nif os.fork() == 0:\n    time.sleep(1); print('Iterations 0: 5', flush=True); os._exit(0)\ntime.sleep(.2); os.kill(os.getpid(), signal.SIGKILL)\n")
    start = f"{sys.executable} {tmp_path}/run.py --websocket-uri w --ps-username fp{job}x1"
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", *start.replace("x1", "x10").split()[1:], "--end"])  # x10 is not x1
    script = f"SLURM_JOB_ID={job}\n{function('reap')}\n{start} --end || echo ended with $?; reap 1; echo restarting; sleep 1.5"
    (tmp_path / "arm.sh").write_text(script)  # from a file, as the launcher: a command line that holds the pattern would be killed too
    said = subprocess.run(["bash", tmp_path / "arm.sh"], timeout=20, check=True, capture_output=True, text=True).stdout
    assert said == "ended with 137\nrestarting\n" and other.poll() is None
    other.kill()


def test_a_full_log_disk_stops_the_arm(tmp_path):
    script = f"LOGS={tmp_path} OUT={tmp_path}\n{function('room')}\nLOG_ROOM_KB=1 room && ! LOG_ROOM_KB=99999999999999 room && grep -q 'under 1 GB' {tmp_path}/ITERS_MISMATCH"
    subprocess.run(["bash", "-c", script], timeout=20, check=True)


def test_time_limits_and_idle_games_are_charged_to_the_right_side(tmp_path):
    write(tmp_path / "run", games=24)
    f = tmp_path / "run" / "results-0.jsonl"
    games = [json.loads(x) for x in f.read_text().splitlines()]
    games[0]["status"] = "timeout"  # no message of the server's
    games[1]["end"] = "-message|All players are inactive."
    games[2]["end"] = "-message|fpA lost due to inactivity."
    f.write_text("".join(json.dumps(g) + "\n" for g in games))
    a = facts(tmp_path / "run")
    assert (a["ours_off_board"], a["theirs_off_board"]) == (2, 2)


def test_decisions_that_never_started_count_among_the_decisions(tmp_path):
    good = write(tmp_path / "ref")
    run = write(tmp_path / "run", stats={"decisions": 98, "skipped": 2})  # 8 of 400 is 2%, and no more
    assert faults(run, good) == []


def test_battles_still_going_are_found_by_their_rooms(tmp_path):
    text = (Path(fp_replay.__file__).parent / "fp9_deep.sbatch").read_text()
    going = next(line for line in text.splitlines() if line.startswith("going() "))
    (tmp_path / "teams").mkdir()
    ask = ["bash", "-c", f"set -euo pipefail; LOGS={tmp_path} OUT={tmp_path}\n{going}\ngoing"]
    count = lambda: int(subprocess.run(ask, capture_output=True, text=True, check=True).stdout)  # noqa: E731
    assert count() == 0
    for g in (1, 2, 10):
        (tmp_path / "teams" / f"battle-gen9randombattle-{g}.json").write_text("{}")
    assert count() == 3
    row = '{{"roomid":"battle-gen9randombattle-{}","pair":0}}\n'
    (tmp_path / "battles.jsonl").write_text(row.format(1) + row.format(10) + row.format(99))  # as many finished as created, but one of another room
    assert count() == 1
    (tmp_path / "battles.jsonl").write_text(row.format(1) + row.format(10) + row.format(2))
    assert count() == 0
