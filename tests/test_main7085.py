"""scripts/netv2_main7085: the rule at its edges and the scorer on made-up shards; play.sh with a made-up worker."""
import gzip
import itertools
import json
import os
import re
import subprocess
import sys
import time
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


# plays a folder's whole list at once; six only after a while (deep_worker.sh), or until the file STOP-front says so
PLAYER = """echo "$(basename $1) $2 $3" >> {0}/played; [ ! -e {0}/broken-$(basename $1) ] || exit 1
if [ "$(basename $1)" = six ] && [ -e {0}/late ]; then bash $(dirname $0)/deep_worker.sh "$1" "$2"; fi
if [ -e "$1/STOP-$2" ]; then sleep 60 > /dev/null 2>&1; fi
while read -r x _; do touch "$1/done/$x.jsonl.gz"; done < "$1/tasks-front.txt"
"""


def home(tmp_path, verdict, fits=True, worse=False, late=False, broken=""):
    """a made-up ~/porygon-runs in which the programs that need a card only leave their files"""
    m, tm = tmp_path / "main7085", tmp_path / "teramatch"
    led, own = m / "code/scripts/netv2_ledger", m / "code/scripts/netv2_main7085"
    for d in (led, own, m / "code/src", m / "new2", tm / "eval", tmp_path / "counter-new", *(tm / x / "cd" for x in ("tera", "control")), m / "sight", m / "challenger"):
        d.mkdir(parents=True)
    (led / "deep.py").write_text("import json, sys\nv = lambda k: sys.argv[sys.argv.index(k) + 1]\nx = " + (".1 * v('--net').endswith('tera.pt')" if worse else "0") + "\nopen(v('--out'), 'w').write('\\n'.join(json.dumps({'kind': 'root', 'v': .5 + x + i}) for i in range(60)))\n")
    (own / "play.sh").write_text(PLAYER.format(tmp_path))
    for n in ("deep_tasks.py", "deep_score.py"):
        (m / "new2" / n).write_text((ROOT / "scripts/netv2_ledger" / n).read_text())
    (m / "new2/near.py").write_text((ROOT / "scripts/netv2_main7085/near.py").read_text())
    (m / "new2/time_worlds.py").write_text(f"import json, sys\njson.dump({{'worlds': int(sys.argv[8]), 'fits': {fits}}} if len(sys.argv) > 7 else {{'worlds': 58}}, open(sys.argv[6], 'w'))\n")
    for f in (*(m / f"{x}.pt" for x in ("P3", "P4", "G")), m / "sight/net.pt", m / "sight/REGISTRATION.sha256", m / "challenger/REGISTRATION.sha256", tm / "tera.pt", tm / "control.pt", tm / "tera/cd/final.pt", tm / "control/cd/final.pt", tm / "DONE"):
        f.write_text(f.name + f.parent.parent.name)
    (tm / "eval/RESULT.txt").write_text(f"{verdict}: made up\n")
    for d in (m / "sight", m / "challenger", tmp_path / "moves"):
        (d / "done").mkdir(parents=True)
        (d / "tasks-front.txt").write_text("one x\ntwo x\n")
    (tmp_path / "moves/REGISTRATION.sha256").touch()
    if broken:
        (tmp_path / f"broken-{broken}").touch()
    if late:  # the challenger is registered two seconds after SIXTURNS has begun
        (m / "challenger/REGISTRATION.sha256").unlink(), (tmp_path / "late").touch()
        (own / "deep_worker.sh").write_text(f'sleep 2; touch {m}/challenger/REGISTRATION.sha256; until [ -e "$1/STOP-$2" ]; do sleep .2; done; rm {tmp_path}/late; echo "six stops" >> {tmp_path}/played\n')
    r = subprocess.run(["bash", ROOT / "scripts/netv2_main7085/follow.sh", "wait"], capture_output=True, text=True, timeout=60, env={**os.environ, "F_HOME": str(tmp_path), "F_PY": sys.executable, "F_WAIT": "1"})
    played = (tmp_path / "played").read_text().splitlines() if (tmp_path / "played").exists() else []
    return m, r, played


def test_after_a_yes_the_searched_match_of_the_tera_inputs(tmp_path):
    m, r, played = home(tmp_path, "ADVANCE")
    assert r.returncode == 0 and played == ["tera front 12", "control front 12", "sight front 12", "challenger back 12", "six front 12", "moves front 12"], r.stdout + r.stderr
    lines = (m / "tera/tasks-front.txt").read_text().splitlines()
    assert len(lines) == 750 and all("--worlds 58 " in x and x.startswith("main7085-W") for x in lines) and (m / "tera/tasks-back.txt").read_text().splitlines() == lines[::-1]
    assert all("--worlds 64 " in x for x in (m / "control/tasks-front.txt").read_text().splitlines())
    assert (m / "tera/net.pt").read_text() == "final.pttera" and "../P3.pt" in (m / "tera/REGISTRATION.sha256").read_text()


def test_start_networks_that_play_differently_stop_it(tmp_path):
    m, r, played = home(tmp_path, "ADVANCE", worse=True)
    assert r.returncode == 1 and "does not treat the two start networks alike" in r.stdout and not played and not (m / "tera").exists()


@pytest.mark.parametrize("verdict", ["CLOSED", "UNDECIDED"])
def test_after_a_no_the_promotion_test_then_six_turns(tmp_path, verdict):
    m, r, played = home(tmp_path, verdict)
    assert r.returncode == 0 and played == ["sight front 12", "challenger back 12", "six front 12", "moves front 12"], r.stdout + r.stderr
    old = "follow wait .*(all games are there|CLOSED, slower|STOPPED)"  # what job.sbatch on dove02 looks for before it helps: these words may only come when nothing is left
    assert [bool(re.search(old, x)) for x in (m / "STATUS").read_text().splitlines()] == [False] * (len((m / "STATUS").read_text().splitlines()) - 1) + [True]
    lines = (m / "six/tasks-front.txt").read_text().splitlines()
    assert len(lines) == 750 and all("--worlds 80 --depth 6 --mean" in x and x.startswith("main7085-H") for x in lines) and (m / "six/net.pt").read_text() == (m / "sight/net.pt").read_text()


def test_six_turns_too_slow_and_no_verdict(tmp_path):
    m, r, played = home(tmp_path / "a", "CLOSED", fits=False)
    assert r.returncode == 0 and "SIXTURNS: CLOSED by its first gate" in r.stdout and played == ["sight front 12", "challenger back 12", "moves front 12"] and not (m / "six").exists()
    m, r, played = home(tmp_path / "b", "NO VERDICT")
    assert r.returncode == 0 and played == ["sight front 12", "challenger back 12", "moves front 12"] and not (m / "code2").exists()


def test_six_turns_use_the_wait_for_the_challenger_and_give_way_to_it(tmp_path):
    m, r, played = home(tmp_path, "UNDECIDED", late=True)
    assert r.returncode == 0 and played == ["sight front 12", "six front 12", "six stops", "challenger back 12", "six front 12", "moves front 12"], r.stdout + r.stderr
    assert "challenger is ready and comes first" in r.stdout and not (m / "six/STOP-front").exists()


@pytest.mark.parametrize("broken", ["sight", "six", "moves"])
def test_a_player_that_fails_is_not_passed_over(tmp_path, broken):
    m, r, played = home(tmp_path, "UNDECIDED", broken=broken)
    assert r.returncode == 1 and f"the player of {broken} failed" in r.stdout and played[-1].startswith(broken) and "nothing is left" not in r.stdout


@pytest.mark.parametrize("slow, fits", [(.004, True), (.007, False)])
def test_a_fixed_search_is_timed_against_the_live_one(tmp_path, monkeypatch, slow, fits, capsys):
    torch = pytest.importorskip("torch")
    import time
    import types
    from collections import Counter

    from scripts.netv2_size import time_worlds

    class Searcher:
        def __init__(self, net, *, weights, worlds, **_):
            self.weights, self.worlds, self.stats = weights, worlds, Counter()

        def decide(self, *_):
            assert (self.worlds, len(self.weights)) in ((64, 8), (80, 6), (64, 6))  # the last one: to warm up
            time.sleep(slow if len(self.weights) == 6 else .0055)
    monkeypatch.setitem(sys.modules, "porygon.v2.model", types.SimpleNamespace(load=lambda *_: types.SimpleNamespace(eval=lambda: None)))
    monkeypatch.setitem(sys.modules, "scripts.netv2_ledger.deepplayer", types.SimpleNamespace(DeepSearcher=Searcher))
    monkeypatch.setattr(time_worlds, "N", 20)
    with gzip.open(tmp_path / "r.json.gz", "wt") as f:
        json.dump({"username": "x", "requests": [{"stream": [], "focal": 0}] * 20}, f)
    (tmp_path / "arms.json").write_text(json.dumps({"sight": {"net": "n", "worlds": 64, "chunk": 64, "seconds": 19, "weights": [.125] * 8}}))
    time_worlds.measure(tmp_path / "r.json.gz", tmp_path / "arms.json", "a", "a", tmp_path / "out.json", json.dumps({"weights": [1 / 6] * 6}), "80")
    got = json.loads((tmp_path / "out.json").read_text())
    assert got["fits"] is fits and [r["worlds"] for r in got["rows"]] == [64, 80] and len(got["option"]["weights"]) == 6


@pytest.mark.parametrize("where", ["home/sighted/ckpt", "shared/runs/r1/x/G9q/checkpoints"])
def test_the_keeper_waits_while_there_is_no_file_and_takes_the_first(tmp_path, where):
    torch = pytest.importorskip("torch")
    s = (ROOT / "scripts/netv2_main7085/challenger.sh").read_text()
    for a, b in (("S=/homes/fr1226/porygon-runs ", f"S={tmp_path}/home "), ("B=/vol/bitbucket/fr1226/porygon-ws-netv2 ", f"B={tmp_path}/shared "),
                 ("PY=/vol/bitbucket/fr1226/gloria/.venv/bin/python;", f"PY={sys.executable};")):
        assert s.count(a) == 1
        s = s.replace(a, b)
    (tmp_path / "keep.sh").write_text(s)
    for d in ("home/sighted/ckpt", "shared/runs/r1/x/G9q/checkpoints"):
        (tmp_path / d).mkdir(parents=True)

    def save(d, n):
        torch.save({"counters": {"steps": n}}, tmp_path / "tmp.pt")
        os.replace(tmp_path / "tmp.pt", tmp_path / d / f"ckpt_{n:011d}.pt")
    save("home/sighted/ckpt", 6985042590)  # none above seven billion: the pattern stays a pattern (2026-12-30)
    env = {**os.environ, "M7_DIR": str(tmp_path / "m"), "M7_AGAIN": "0.2"}
    p = subprocess.Popen(["bash", str(tmp_path / "keep.sh"), "keep"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    try:
        with pytest.raises(subprocess.TimeoutExpired):
            p.wait(1.5)
        save(where, 7081000000)  # too early
        save(where, 7086012345)
        assert p.wait(40) == 0 and p.stderr.read() == ""
    finally:
        p.kill()
    assert torch.load(tmp_path / "m/challenger/base.pt")["counters"]["steps"] == 7086012345
    assert "7086012345 decisions" in (tmp_path / "m/challenger/STATUS").read_text()


def test_the_helper_gives_way_and_ends_in_time(tmp_path):
    """The spare card: SIXTURNS until the challenger is there, then the challenger, and no new shard after its time. Only its own list is stopped."""
    m = tmp_path / "main7085"
    own = m / "code/scripts/netv2_main7085"
    own.mkdir(parents=True)
    # a worker plays one shard of its list every half second until its stop file or the end of the list
    (own / "play.sh").write_text('bash $(dirname $0)/deep_worker.sh "$1" "$2"; [ ! -e "$1/STOP-$2" ] || sleep 60 > /dev/null 2>&1\n')
    (own / "deep_worker.sh").write_text(f'while read -r x _; do [ ! -e "$1/STOP-$2" ] || exit 0; [ -e "$1/done/$x.jsonl.gz" ] && continue; echo "$(basename $1) $x" >> {tmp_path}/played; sleep .5; touch "$1/done/$x.jsonl.gz"; done < "$1/tasks-$2.txt"\n')
    for d, n in (("sight", 1), ("six", 60), ("challenger", 60)):
        (m / d / "done").mkdir(parents=True)
        (m / d / "tasks-front.txt").write_text("".join(f"{d}-{k} x\n" for k in range(n)))
        if d != "challenger":
            (m / d / "REGISTRATION.sha256").touch()
    run = subprocess.Popen(["bash", ROOT / "scripts/netv2_main7085/helper.sh", "8", str(int(time.time()) + 9)], env={**os.environ, "F_HOME": str(tmp_path), "F_WAIT": "1"}, stdout=subprocess.PIPE, text=True)
    time.sleep(4)
    (m / "challenger/REGISTRATION.sha256").touch()
    out = run.communicate(timeout=40)[0]
    played = (tmp_path / "played").read_text().split("\n")[:-1]
    order = [k for k, _ in itertools.groupby(x.split()[0] for x in played)]
    assert run.returncode == 0 and order == ["sight", "six", "challenger"] and "ends" in out, (order, out)
    assert played[1] == "six six-30" and "challenger challenger-30" in played and len(played) < 40 and not list(m.glob("*/STOP-*"))
    assert len(list(m.glob("*/done/*"))) == len(played), "every shard that was begun is finished"


@pytest.mark.parametrize("cores", [1, 9999])
def test_a_promotion_comes_before_whatever_follows_its_match(tmp_path, cores):
    """follow.sh more on the big machine: MAIN7085's promotion before SIXTURNS, SIXTURNS' before netv2_moves; one that fails does not stop the matches; a small machine promotes nothing"""
    m, _, _ = home(tmp_path, "NO VERDICT")
    (tmp_path / "played").unlink(missing_ok=True)
    for d in (m / "sight", m / "challenger", m / "six", tmp_path / "moves"):
        (d / "done").mkdir(parents=True, exist_ok=True)
        [f.unlink() for f in (d / "done").iterdir()]
        (d / "tasks-front.txt").write_text("one x\ntwo x\n"), (d / "REGISTRATION.sha256").touch()
    (tmp_path / "teramatch/eval/RESULT.txt").write_text("UNDECIDED: made up\n")
    (tmp_path / "promote").mkdir()
    (tmp_path / "promote/promote.sh").write_text(f'echo "promote $1" >> {tmp_path}/played; mkdir -p {tmp_path}/promote/$1; touch {tmp_path}/promote/$1/DONE; [ "$1" = SIXTURNS ]\n')
    r = subprocess.run(["bash", ROOT / "scripts/netv2_main7085/follow.sh", "more", "back", "15"], capture_output=True, text=True, timeout=60, env={**os.environ, "F_HOME": str(tmp_path), "F_PY": sys.executable, "F_WAIT": "1", "F_CORES": str(cores)})
    did = [x.split()[0] if x.split()[0] != "promote" else x for x in (tmp_path / "played").read_text().splitlines()]
    assert r.returncode == 0, r.stdout + r.stderr
    assert did == (["sight", "challenger", "promote MAIN7085", "six", "promote SIXTURNS", "moves"] if cores == 1 else ["sight", "challenger", "six", "moves"])
    assert ("the promotion of MAIN7085 stands still" in r.stdout) == (cores == 1) and not list((tmp_path / "promote").glob("promote-*"))
