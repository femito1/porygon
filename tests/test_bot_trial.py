"""A challenger that is ready goes online by itself, never beside the old bot, and start.sh plays the trial wherever the bot is started (scripts/pkmnbot/live)."""
import hashlib
import json
import os
import shutil
import subprocess
import time as time_
from pathlib import Path

import pytest

LIVE = Path(__file__).parents[1] / "scripts/pkmnbot/live"
sha = lambda x: hashlib.sha256(x if isinstance(x, bytes) else x.read_bytes()).hexdigest()[:16]  # noqa: E731


def go(t, check="MAIN7085", arm="main", srun="echo gone", time="1-05:00:31", plays=True, move_after=None, more=None):
    b, d, p = t / "bin", t / "bot", t / "promote"
    b.mkdir(), (d / "live").mkdir(parents=True), (p / check / "trial").mkdir(parents=True)
    left = f'if [ "$1" = -j ]; then echo {time}; else echo "7.1 bot"; echo "8.batch batch"; fi'
    if move_after:  # the job is nearly over; the bot is in another one from the third look on
        left = f'n=$(($(cat {t}/n 2>/dev/null) + 1)); echo $n > {t}/n; if [ "$1" = -j ]; then [ "$2" = 7 ] && echo 2:10:00 || echo 1-00:00:00; elif [ $n -gt {move_after} ]; then echo "9.1 bot"; else echo "7.1 bot"; fi'
    for n, x in {"squeue": left, "srun": f'echo "srun $2" >> {t}/calls; {srun}'}.items():
        (b / n).write_text(f"#!/bin/bash\n{x}\n"), (b / n).chmod(0o755)
    (d / "start-in-job.sh").write_text(f'echo "start $1 $(cat {d}/TRIAL 2>/dev/null)" >> {t}/calls\n' + (f'''[ -e {d}/TRIAL ] && {{ echo "Z battle-gen9randombattle-1755300 starts" >> {d}/live/bot.log; echo "Z battle-gen9randombattle-1755299 starts" >> {d}/live/bot.log; echo '{{"battle": "x", "trial": "trial-4"}}' >> {d}/live/results.jsonl; }}\n''' if plays else ""))
    (d / "live/bot.log").write_text("Z battle-gen9randombattle-1755001 starts\n"), (d / "live/results.jsonl").write_text('{"battle": "w", "trial": "trial-3"}\n'), (t / "calls").write_text("")
    f = p / check / "trial"
    (f / "new.pt").write_text("the new network"), (f / "arms.json").write_text(json.dumps({"live": {}, arm: {"net": str(d / f"new-{check}.pt")} if arm == "main" else {}}) + "\n")
    (f / "READY").write_text(f"{check} {arm} {sha(f / 'new.pt')}\n")
    if more:
        more(d, f)
    r = subprocess.run(["bash", LIVE / "trial.sh"], env=dict(os.environ, PATH=f"{b}:{os.environ['PATH']}", BOT_DIR=str(d), PROMOTE_DIR=str(p), POLL="0.2" if plays else "0.05", USER="u"), timeout=50, capture_output=True, text=True)
    for _ in range(50):  # the last start goes on by itself after the script's end
        if (calls := (t / "calls").read_text().splitlines()) and calls[-1].startswith("start") or srun != "echo gone":
            break
        time_.sleep(.1)
    return r, calls, d, p


def test_the_trial_goes_online_with_the_new_network(tmp_path):
    r, calls, d, p = go(tmp_path)
    line = f"trial-4 {sha(d / 'trial-4-arms.json')} new-MAIN7085.pt {sha(b'the new network')}"
    assert r.returncode == 0 and calls == ["srun --jobid=7", f"start 7 {line}"], (p / "STATUS").read_text() + r.stderr
    assert (p / "ONLINE").read_text() == "trial-4 MAIN7085 main 1755299\n" and (d / "new-MAIN7085.pt").read_text() == "the new network"


def test_six_turns_need_no_network(tmp_path):
    r, calls, d, p = go(tmp_path, "SIXTURNS", "six")
    assert r.returncode == 0 and calls[-1].endswith(" - -") and not list(d.glob("new-*")) and "SIXTURNS six" in (p / "ONLINE").read_text()


def own_program(d, f):
    """the live bot's program and the trial's, each with its list of files"""
    for x, text in ((d / "code-best", "old"), (f / "code", "new")):
        x.mkdir(parents=True), (x / "host.js").write_text(text)
    (d / "repo.md5").write_text("old list\n"), (f / "repo.md5").write_text(subprocess.run(["md5sum", "./host.js"], cwd=f / "code", capture_output=True, text=True).stdout)
    (f / "PARITY").write_text(hashlib.sha256((f / "repo.md5").read_bytes()).hexdigest() + "\n")


def test_the_trials_own_program_takes_the_live_ones_place(tmp_path):
    r, calls, d, p = go(tmp_path, "DEDUCE", "deduce", more=own_program)
    assert r.returncode == 0 and calls[-1].endswith(" - -") and "DEDUCE deduce" in (p / "ONLINE").read_text(), r.stderr
    assert (d / "code-best/host.js").read_text() == "new" and "host.js" in (d / "repo.md5").read_text() and (d / "code-before-trial-4/host.js").read_text() == "old"


def test_and_goes_back_if_no_battle_comes(tmp_path):
    r, calls, d, p = go(tmp_path, "DEDUCE", "deduce", plays=False, more=own_program)
    assert r.returncode == 1 and calls[-1] == "start 7 " and (d / "code-best/host.js").read_text() == "old" and (d / "repo.md5").read_text() == "old list\n"
    assert (p / "DEDUCE/trial/code/host.js").read_text() == "new" and not (d / "code-before-trial-4").exists()


def test_a_program_that_cannot_be_put_in_place_changes_nothing(tmp_path):
    def more(d, f):
        own_program(d, f)
        (d / "repo.md5.tmp").mkdir()  # the copy of the new list ends in there, and the list itself cannot be replaced
        (d / "repo.md5.tmp/x").touch()
    r, calls, d, p = go(tmp_path, "DEDUCE", "deduce", more=more)
    assert r.returncode == 1 and calls[-1] == "start 7 " and not (d / "TRIAL").exists() and "could not be put in place" in (p / "STATUS").read_text(), (p / "STATUS").read_text()
    assert (d / "code-best/host.js").read_text() == "old" and (d / "repo.md5").read_text() == "old list\n"


@pytest.mark.parametrize("spoil", [lambda f: shutil.rmtree(f / "code"), lambda f: (f / "PARITY").unlink(), lambda f: (f / "code/host.js").write_text("another"), lambda f: (f / "repo.md5").write_text("another\n")])
def test_deduce_never_without_the_program_that_was_compared(tmp_path, spoil):
    """Found by Codex astra, 2027-01-02: without its folder the trial would have begun in the live bot's program."""
    r, calls, d, p = go(tmp_path, "DEDUCE", "deduce", more=lambda d, f: (own_program(d, f), spoil(f)))
    assert r.returncode == 1 and not [c for c in calls if c] and (d / "code-best/host.js").read_text() == "old" and "not the one that was compared" in (p / "STATUS").read_text()


def test_a_bot_that_does_not_leave_is_never_doubled(tmp_path):
    r, calls, d, p = go(tmp_path, srun="echo still")
    assert r.returncode == 1 and not any(c.startswith("start") for c in calls) and not (d / "TRIAL").exists() and "a person has to look" in (p / "STATUS").read_text()


def test_without_a_battle_the_bot_plays_as_before(tmp_path):
    r, calls, d, p = go(tmp_path, plays=False)
    assert r.returncode == 1 and calls[-2:] == ["srun --jobid=7", "start 7 "] and not (d / "TRIAL").exists() and not (p / "ONLINE").exists()


def test_not_in_the_last_hours_of_a_job(tmp_path):
    r, calls, d, p = go(tmp_path, move_after=6)
    assert r.returncode == 0 and calls[0] == "srun --jobid=9" and calls[1].startswith("start 9 trial-4")


def start(t, trial=None):
    d = t / "porygon-runs/bot"
    (d / "code-best/scripts/pkmnbot").mkdir(parents=True)
    (d / "code-best/scripts/pkmnbot/run.sh").write_text('printf "%s\\n" "$@"\n')
    for f in ("sight.pt", "P4.pt", "new-MAIN7085.pt"):
        (d / f).write_text(f)
    (d / "common.sh").touch(), (d / "best.json").write_text("{}"), (d / "LANES").write_text("3\n"), (d / "trial-4-arms.json").write_text('{"live": {}, "main": {}}\n')
    (d / "repo.md5").write_text(subprocess.run(["md5sum", "scripts/pkmnbot/run.sh"], cwd=d / "code-best", capture_output=True, text=True).stdout)
    if trial:
        (d / "TRIAL").write_text(trial.format(arms=sha(d / "trial-4-arms.json"), new=sha(d / "new-MAIN7085.pt")))
    s = (LIVE / "start.sh").read_text().replace("7969697382c42b9d 48926a2c88fe211a", f"{sha(d / 'sight.pt')} {sha(d / 'P4.pt')}")
    (d / "start.sh").write_text(s)
    r = subprocess.run(["bash", d / "start.sh", "--check"], env=dict(os.environ, HOME=str(t)), capture_output=True, text=True, timeout=20)
    return r.returncode, r.stdout.split("\n")[:-1][1:]


def test_start_plays_the_trial_or_the_live_bot(tmp_path):
    assert start(tmp_path / "a") == (0, ["--deep", "{}", "--lanes", "3", "--check"])
    want = ["--trial", "trial-4", "--arms", '{"live": {}, "main": {}}', "--lanes", "3", "--check"]
    assert start(tmp_path / "b", "trial-4 {arms} new-MAIN7085.pt {new}\n") == (0, want) == start(tmp_path / "c", "trial-4 {arms} - -\n")
    assert start(tmp_path / "d", "trial-4 {arms} new-MAIN7085.pt 0123\n")[0] == 1 == start(tmp_path / "e", "trial-4 0123 - -\n")[0]
