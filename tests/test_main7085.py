"""scripts/netv2_main7085: the rule at its edges and the scorer on made-up shards; play.sh with a made-up worker."""
import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "netv2_ledger"))
sys.path.insert(0, str(ROOT / "scripts" / "netv2_main7085"))
import deep_tasks  # noqa: E402
import score  # noqa: E402


def gains(p3, g, n=3000):
    """per opponent: that many quarter points won, spread one by one over n pairs"""
    return {f: [(.25 if q > 0 else -.25) if i < abs(q) else 0. for i in range(n)] for f, q in (("P3", p3), ("G", g))}


@pytest.mark.parametrize("p3, g, says", [(300, 300, "ADVANCE"), (0, 0, "RETAIN"), (-300, -300, "RETAIN"), (600, -60, "ADVANCE"), (600, -61, "RETAIN"), (-61, 600, "RETAIN"), (2, 2, "ADVANCE"), (1, 2, "RETAIN")])
def test_the_rule(p3, g, says):  # -60 quarter points of 3,000 pairs are exactly -0.5 points
    d = gains(p3, g)
    m, se = score.estimate(d)
    assert score.decide(d) == says and (says == "RETAIN" or m - 1.96 * se > 0)


def test_the_list():
    names = [(f"main7085-{a}-{k}", *deep_tasks.task(f"main7085-{a}-{k}")) for k in range(375) for a in ("P3", "G")]
    assert {n[2] for n in names} == set(range(8451000, 8451375)) | set(range(8451500, 8451875)) and {n[3] for n in names} == {8}
    assert deep_tasks.task("main7085-G-0")[3] == deep_tasks.task("sightsearch-G-0")[3]  # the live search, as in SIGHT's test
    with pytest.raises(AssertionError):
        deep_tasks.task("main7085-CP3-0")


def folder(root, name, gain, monkeypatch):
    (root / name / "done").mkdir(parents=True)
    (root / name / "net.pt").write_text(name)
    left = dict(gain)
    for f in ("P3", "G"):
        for k in range(375):
            r = [{"kind": "config"}]
            for p in range(8):
                q = (left[f] > 0) - (left[f] < 0)
                left[f] -= q
                r += [{"kind": "game", "id": f"{p}:0", "score": .5}, {"kind": "game", "id": f"{p}:1", "score": .5 + q / 2}]
            with gzip.open(root / name / "done" / f"main7085-{f}-{k}.jsonl.gz", "wt", 1) as out:
                out.write("\n".join(map(json.dumps, [*r, {"kind": "end", "errors": 0}])))
    return root / name


def test_a_whole_score_and_a_missing_shard(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(score, "check", lambda *a: None)
    a, b = folder(tmp_path, "new", {"P3": 300, "G": 300}, monkeypatch), folder(tmp_path, "sight", {"P3": 0, "G": 0}, monkeypatch)
    score.main(a, b)
    said = capsys.readouterr().out.splitlines()
    assert said[0] == "ADVANCE" and said[1].startswith("challenger minus incumbent: +2.50 [") and "3000 pairs" in said[1]
    score.main(b, a)
    assert capsys.readouterr().out.splitlines()[0] == "RETAIN"
    (b / "done" / "main7085-G-374.jsonl.gz").unlink()
    with pytest.raises(SystemExit, match="NO VERDICT: sight: 1 of 750"):
        score.main(a, b)
    assert capsys.readouterr().out == ""


def runner(tmp_path, worker):
    r = tmp_path / "sight"
    (r / "code/scripts/netv2_ledger").mkdir(parents=True)
    for d in ("claims", "parts", "done"):
        (r / d).mkdir()
    (r / "tasks-front.txt").write_text("".join(f"main7085-P3-{k} deep 1 8\n" for k in range(3)))
    (r / "code/scripts/netv2_ledger/deep_worker.sh").write_text(worker)
    return r


def play(r, **env):
    return subprocess.run(["bash", ROOT / "scripts/netv2_main7085/play.sh", r, "front", "2"], capture_output=True, text=True, timeout=60, env={**os.environ, "PLAY_AGAIN": "0", **env})


def test_the_runner_goes_on_until_all_are_there_and_frees_dead_claims(tmp_path):
    r = runner(tmp_path, 'k=$(ls "$1/done" | wc -l); [ -d "$1/claims/main7085-P3-$k" ] && exit; mkdir "$1/claims/main7085-P3-$k"; echo "$(hostname) x" > "$1/claims/main7085-P3-$k/who"; touch "$1/done/main7085-P3-$k.jsonl.gz"\n')
    (r / "claims/main7085-P3-1").mkdir()
    (r / "claims/main7085-P3-1/who").write_text("deadhost.doc x\n")  # no sign of life from it
    done = play(r)
    assert done.returncode == 0 and "all 3" in done.stdout and len(list((r / "done").iterdir())) == 3


def test_the_runner_leaves_a_living_machine_its_claim_and_stops_when_nothing_comes(tmp_path):
    r = runner(tmp_path, "exit 0\n")
    (r / "claims/main7085-P3-0").mkdir()
    (r / "claims/main7085-P3-0/who").write_text("otherhost.doc x\n")
    (r / "beat-otherhost").touch()
    done = play(r)
    assert done.returncode == 1 and "STOPPED: nothing new in 60 rounds, 0 of 3" in done.stdout and (r / "claims/main7085-P3-0").exists()
