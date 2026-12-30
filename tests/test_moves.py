"""scripts/netv2_moves: the rule at its edges, the list, the scorer on made-up shards, the place in the queue, and random games in which only the hidden moves may be told."""
import gzip
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
for x in ("netv2_ledger", "netv2_main7085", "netv2_moves"):
    sys.path.insert(0, str(ROOT / "scripts" / x))
import deep_tasks  # noqa: E402
import moves_score  # noqa: E402


def gains(p3, g, n=1200):
    """per opponent: that many quarter points won, spread one by one over n pairs"""
    return {f: [(.25 if q > 0 else -.25) if i < abs(q) else 0. for i in range(n)] for f, q in (("P3", p3), ("G", g))}


@pytest.mark.parametrize("p3, g, says", [(96, 96, "BUILD"), (96, 95, "CLOSED"), (191, 1, "BUILD"), (192, 0, "CLOSED"), (300, -10, "CLOSED"), (0, 0, "CLOSED"), (-300, -300, "CLOSED")])
def test_the_rule(p3, g, says):  # 96 quarter points of 1,200 pairs are exactly +2 points
    assert moves_score.decide(gains(p3, g)) == says


def test_plus_two_without_certainty_is_not_enough():
    d = {f: [1., -1.] * 588 + [1.] * 24 for f in ("P3", "G")}  # +2 points, but the lower end is below 0
    m, se = moves_score.estimate(d)
    assert round(m, 9) == 2 and m - 1.96 * se < 0 and moves_score.decide(d) == "CLOSED"


def test_the_list():
    t = {a: [deep_tasks.task(f"moves-{a}-{k}") for k in range(150)] for a in ("P3", "MP3", "G", "MG")}
    assert [x[1] for x in t["P3"]] == [x[1] for x in t["MP3"]] == list(range(8461000, 8461150)) and [x[1] for x in t["G"]] == [x[1] for x in t["MG"]] == list(range(8461500, 8461650))
    for a in ("P3", "G"):  # the live search, as in MAIN7085; the other one differs by one option only
        assert t[a][0][3] == deep_tasks.task(f"main7085-{a}-0")[3] and t[f"M{a}"][0][3] == [*t[a][0][3], "--know", "moves"]
    used = [range(s + o, s + o + n) for p, (s, n, _) in deep_tasks.PHASES.items() if p not in ("moves", "movessmoke") for o in (0, 500)]
    assert not any(x[1] in r for a in t.values() for x in a for r in used)
    with pytest.raises(AssertionError):
        deep_tasks.task("main7085-MP3-0")


def test_a_whole_score_and_a_missing_shard(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(moves_score, "check", lambda *a: None)
    (tmp_path / "done").mkdir()
    (tmp_path / "net.pt").write_text("x")
    for p, left in (("", 0), ("M", 200)):
        for f in ("P3", "G"):
            n = left
            for k in range(150):
                r = [{"kind": "config"}]
                for i in range(8):
                    q, n = int(n > 0), n - int(n > 0)
                    r += [{"kind": "game", "id": f"{i}:0", "score": .5}, {"kind": "game", "id": f"{i}:1", "score": .5 + q / 2}]
                why = {"told: Pokemon": 98, "told: Pokemon with a hidden move": 50, "told: hidden moves": 70, "untold: a disguise": 2} if p else {}
                with gzip.open(tmp_path / "done" / f"moves-{p}{f}-{k}.jsonl.gz", "wt", 1) as out:
                    out.write("\n".join(map(json.dumps, [*r, {"kind": "end", "errors": 0, "why": why}])))
    moves_score.main(tmp_path)
    said = capsys.readouterr().out.splitlines()
    assert said[0] == "BUILD" and "minus usual: +4.17 [" in said[1] and "1200 pairs" in said[1] and "(2.00%)" in said[4]
    (tmp_path / "done/moves-MG-149.jsonl.gz").unlink()
    with pytest.raises(SystemExit, match="NO VERDICT: 1 of 600"):
        moves_score.main(tmp_path)


def test_it_is_played_after_everything_that_was_registered_before(tmp_path):
    m = tmp_path / "main7085"
    (m / "code/scripts/netv2_main7085").mkdir(parents=True)
    (m / "code/scripts/netv2_main7085/play.sh").write_text(f'echo "$(basename $1)" >> {tmp_path}/played; [ "$(basename $1)" != six ] || echo "x follow wait (a40): SIXTURNS: all games are there" >> {m}/STATUS; echo 1 > $1/done/1\n')
    (m / "STATUS").write_text("")
    for d in (m / "sight", m / "challenger", tmp_path / "moves"):
        (d / "done").mkdir(parents=True)
        (d / "REGISTRATION.sha256").touch()
        (d / "tasks-front.txt").write_text("one\n")
    run = subprocess.Popen(["bash", ROOT / "scripts/netv2_main7085/follow.sh", "more", "back", "15"], env={**os.environ, "F_HOME": str(tmp_path), "F_WAIT": "1"}, stdout=subprocess.DEVNULL)
    with pytest.raises(subprocess.TimeoutExpired):
        run.wait(4)
    assert (tmp_path / "played").read_text().split() == ["sight", "challenger"]  # SIXTURNS is not decided yet: it waits
    (m / "six/done").mkdir(parents=True)
    (m / "six/tasks-front.txt").write_text("one\n")
    (m / "six/REGISTRATION.sha256").touch()
    assert run.wait(20) == 0 and (tmp_path / "played").read_text().split() == ["sight", "challenger", "six", "moves"]


@pytest.mark.skipif(not (ROOT / "pokemon-showdown/dist/sim").exists() or not shutil.which("node"), reason="no built Showdown")
@pytest.mark.parametrize("only", ["", "Zoroark,Ditto"])
def test_only_the_hidden_moves_are_told(only):
    r = subprocess.run(["node", ROOT / "scripts/netv2_moves/check.js", "5", "3"], capture_output=True, text=True, timeout=110, env={**os.environ, "ONLY": only})
    assert r.returncode == 0 and "WRONG" not in r.stdout and "real moves in the told world" in r.stdout, r.stdout[-1500:] + r.stderr[-500:]
