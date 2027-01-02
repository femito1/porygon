"""The check against Foul Play compares two different players: each arm with its own network and its own search (scripts/netv2_harm)."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

HARM = Path(__file__).parents[1] / "scripts/netv2_harm"
sys.path.insert(0, str(HARM))
import arms  # noqa: E402
import score  # noqa: E402

NEW = "0123456789abcdef"


def played(d, check="MAIN7085", sha=NEW, parts=score.PARTS, seed=8303000, search=None, net=None):
    """A folder as run.sh leaves it. search: {(part, arm): the search it was really played with}."""
    d.mkdir()
    p = arms.players(check, d)
    for a, s in p.items():
        (d / f"{a}.json").write_text(json.dumps(s) + "\n")
    sums = {"net.pt": arms.LIVE, "P4.pt": score.P4, "new.pt": sha, **{f"{a}.json": hashlib.sha256((d / f"{a}.json").read_bytes()).hexdigest() for a in p}}
    listed = "".join(f"{v}{'0' * (64 - len(v))}  {k}\n" for k, v in sums.items())
    for f in ("REGISTRATION.sha256", "start.sha256", "end.sha256"):
        (d / f).write_text(listed)
    (d / "STATUS").write_text(f"2026-12-31T00:00:00Z prepared, {check}, seed {seed}, new network {sha}\n2026-12-31T06:00:00Z COMPLETE\n")
    for k, (part, first, more, games) in enumerate(parts):
        for a in ("new", "live"):
            run = d / f"runs/{part}/{a}/foulplay-net-20261231-0{k}{'0' if a == first else '3'}000-1-200000"
            run.mkdir(parents=True)
            s = (search or {}).get((part, a), p[a])
            (run / "manifest.txt").write_text(f"kind: foulplay-net\nargs: {d}/{(net or {}).get((part, a), 'net' if a == 'live' else 'new')}.pt {games} --gen 9 --seed {seed + more} --k 12 --fp-iters 200000 "
                                              f"--temperature 0.5 --device cuda --deep {json.dumps(s)} (K=12 clients=4)\n")
    return d


def test_the_registered_checks_pass(tmp_path):
    assert score.design(played(tmp_path / "a")) == []
    assert score.design(played(tmp_path / "b", "SIXTURNS", arms.LIVE)) == []


def test_two_identical_searches_are_rejected_in_sixturns(tmp_path):
    """What the old program did: the eight-turn search for both players."""
    both = {(p, "new"): arms.players("SIXTURNS", tmp_path / "a")["live"] for p, *_ in score.PARTS}
    bad = score.design(played(tmp_path / "a", "SIXTURNS", arms.LIVE, search=both))
    assert "one/new: not SIXTURNS's search" in bad and "two/both players are the same one: nothing is compared" in bad
    d = played(tmp_path / "b", "SIXTURNS", arms.LIVE, search={k: arms.players("SIXTURNS", tmp_path / "b")["live"] for k in both})
    for f in ("new.json",):  # also when the registered file itself has the live search, and the list of files agrees with it
        (d / f).write_text((d / "live.json").read_text())
        for x in ("REGISTRATION.sha256", "start.sha256", "end.sha256"):
            rows = [r for r in (d / x).read_text().splitlines() if not r.endswith(f)]
            (d / x).write_text("\n".join([*rows, f"{hashlib.sha256((d / f).read_bytes()).hexdigest()}  {f}"]) + "\n")
    assert "registered both players are the same one: nothing is compared" in score.design(d)


def test_one_wrong_arm_in_one_part_is_enough(tmp_path):
    six, eight = arms.players("SIXTURNS", tmp_path / "a")["new"], arms.players("SIXTURNS", tmp_path / "a")["live"]
    assert score.design(played(tmp_path / "a", "SIXTURNS", arms.LIVE, search={("two", "live"): six})) == ["two/live: not SIXTURNS's search", "two/both players are the same one: nothing is compared"]
    for i, change in enumerate(({"worlds": 64}, {"chunk": 64}, {"weights": [0.125] * 8}, {"min_prob": 0.02}, {"counter": True})):
        d = tmp_path / f"c{i}"
        assert score.design(played(d, "SIXTURNS", arms.LIVE, search={("one", "new"): six | {"other": f"{d}/P4.pt"} | change})) == ["one/new: not SIXTURNS's search"]
    assert eight != six


def test_the_network_belongs_to_the_check(tmp_path):
    assert any("the live network" in x for x in score.design(played(tmp_path / "a", "MAIN7085", arms.LIVE)))
    assert any("another network" in x for x in score.design(played(tmp_path / "b", "SIXTURNS", NEW)))
    assert "one/new: other settings" in score.design(played(tmp_path / "c", net={("one", "new"): "net"}))


def test_a_changed_file_or_order_is_seen(tmp_path):
    d = played(tmp_path / "a")
    (d / "new.json").write_text((d / "new.json").read_text().replace("19", "18"))
    assert "new.json: not the registered one" in score.design(d)
    d = played(tmp_path / "b", parts=(("one", "live", 0, 504), ("two", "live", 10, 504)))
    assert score.design(d, score.PARTS[1:]) == ["one: the arms in the other order"]


@pytest.mark.parametrize(("check", "sha", "ok"), [("MAIN7085", NEW, True), ("MAIN7085", arms.LIVE, False), ("SIXTURNS", arms.LIVE, True), ("SIXTURNS", NEW, False)])
def test_writing_refuses_what_is_no_comparison(tmp_path, check, sha, ok):
    r = subprocess.run([sys.executable, HARM / "arms.py", "write", check, tmp_path, sha], capture_output=True, text=True)
    assert (r.returncode == 0) == ok == (tmp_path / "new.json").exists()


def test_the_table_is_what_was_played_and_what_is_online():
    live = json.loads((HARM.parents[0] / "pkmnbot/best.json").read_text())
    assert {k: v for k, v in live.items() if k != "other"} == {k: v for k, v in arms.EIGHT.items() if k != "other"}
    assert arms.SIX["weights"] == [0.16666666666666666] * 6 and arms.SIX["worlds"] == arms.SIX["chunk"] == 80
    tasks = (HARM.parents[0] / "netv2_ledger/deep_tasks.py").read_text()
    assert '"--worlds 80 --depth 6"' in tasks


def test_the_arms_of_the_trial(tmp_path):
    for check, sha, name in (("MAIN7085", "new-main.pt", "main"), ("SIXTURNS", "unused", "six")):
        r = subprocess.run([sys.executable, HARM / "arms.py", "trial", check, "/bot", sha, tmp_path / "t.json"], capture_output=True, text=True, check=True)
        a = json.loads((tmp_path / "t.json").read_text())
        assert r.stdout.split() == ["live", name] == list(a) and a["live"] != a[name] and a["live"]["other"] == "/bot/P4.pt"
        assert ("net" in a[name]) == (check == "MAIN7085")


def cluster(tmp_path, match="ADVANCE", harm="ON TO THE ARENA TRIAL", games=True, clean=True):
    """a made-up ~/porygon-runs in which every program that needs a card only leaves its files and a line in `did`"""
    m, p, did = tmp_path / "main7085", tmp_path / "promote/new", tmp_path / "did"
    for d in (m / "code2/scripts/netv2_main7085", m / "code2/scripts/netv2_ledger", m / "code2/src/porygon/v2", m / "challenger", m / "six", m / "sight", p, tmp_path / "bot/code-best/scripts/pkmnbot"):
        d.mkdir(parents=True)
    for f in ("scripts/netv2_ledger/deep.py", *(f"src/porygon/v2/{x}.py" for x in ("damage", "model", "stacked"))):
        (m / "code2" / f).touch()
    (m / "challenger/net.pt").write_text("the new network"), (m / "six/net.pt").write_text("the live network")
    (m / "code2/scripts/netv2_main7085/score.py").write_text(f"import sys\nopen({str(did)!r}, 'a').write('match ' + ' '.join(x.split('/')[-1] for x in sys.argv[1:]) + '\\n')\nprint({match!r})\nprint('numbers')\n")
    (p / "run.sh").write_text(f'echo "$5 $2 $4" >> {did}; [ "$5" = prepare ] && touch "$1/REGISTRATION.sha256" && exit; mkdir "$1/runs"; ' + ('echo "x COMPLETE" | sed "s/x /xZ /" >> "$1/STATUS"\n' if games else 'echo "FAILED one" >> "$1/STATUS"; exit 1\n'))
    (p / "score.py").write_text(f"open({str(did)!r}, 'a').write('harm score\\n')\nprint('new minus live: -> {harm}')\n")
    (p / "arms.py").write_text((HARM / "arms.py").read_text())
    (p / "test-lanes.sh").write_text(f'echo "test $LANES_TRIAL $1" >> {did}; grep -c "$(dirname "$LANES_ARMS")/new.pt" "$LANES_ARMS" >> {did}; echo "{"COMPLETE" if clean else "NOT COMPLETE"}, nothing left behind"\n')
    return did


def promote(tmp_path, check):
    r = subprocess.run(["bash", HARM / "promote.sh", check], capture_output=True, text=True, timeout=60, env={"PATH": "/usr/bin:/bin", "F_HOME": str(tmp_path), "F_PY": sys.executable})
    d, did = tmp_path / "promote" / check, tmp_path / "did"
    return r, d, did.read_text().splitlines() if did.exists() else []


def test_a_whole_promotion_is_done_once(tmp_path):
    cluster(tmp_path)
    r, d, did = promote(tmp_path, "MAIN7085")
    assert r.returncode == 0, r.stdout + r.stderr
    assert did == ["match challenger sight", "prepare MAIN7085 8303000", "play MAIN7085 8303000", "harm score", "test trial-4:live,main rough", "1"]
    sha = hashlib.sha256(b"the new network").hexdigest()[:16]
    assert (d / "trial/READY").read_text() == f"MAIN7085 main {sha}\n" and json.loads((d / "trial/arms.json").read_text())["main"]["net"] == f"{tmp_path}/bot/new-MAIN7085.pt"
    assert promote(tmp_path, "MAIN7085")[2] == did, "nothing twice"
    (d / "DONE").unlink()  # the machine died after the last step
    assert promote(tmp_path, "MAIN7085")[2] == did and (d / "DONE").read_text() == "ready for the arena trial\n"


def test_six_turns_with_the_live_network(tmp_path):
    cluster(tmp_path)
    r, d, did = promote(tmp_path, "SIXTURNS")
    assert did == ["match six sight H", "prepare SIXTURNS 8304000", "play SIXTURNS 8304000", "harm score", "test trial-4:live,six rough", "0"], r.stdout + r.stderr
    a = json.loads((d / "trial/arms.json").read_text())
    assert a["six"] == arms.SIX | {"other": f"{tmp_path}/bot/P4.pt"} and a["live"]["worlds"] == 64


def deduce(tmp_path, verdict="ADVANCE", name="RESULT.txt"):
    """the folders of DEDUCE's match and of its program, beside the made-up ones of cluster()"""
    x, n, live = tmp_path / "deduce-match", tmp_path / "promote/deduce-new", tmp_path / "bot/code-best"
    for d in (x / "code/scripts/netv2_ledger", x / "code/src/porygon/v2", n, live / "scripts/netv2_ledger"):
        d.mkdir(parents=True, exist_ok=True)
    for f in ("deep.py", "deepplayer.py", "host.js", "worlds.js", "evidence.js", "damage.py", "model.py", "stacked.py"):
        (n / f).write_text("match " + f)
        if f != "evidence.js":
            (x / "code" / ("src/porygon/v2" if f in ("damage.py", "model.py", "stacked.py") else "scripts/netv2_ledger") / f).write_text("match " + f)
    (n / "FILES.sha256").write_text(subprocess.run(["sha256sum", *(f.name for f in sorted(n.iterdir()))], cwd=n, capture_output=True, text=True).stdout)
    (x / "code/scripts/netv2_ledger/DEDUCE_WORLDS").write_text("62\n"), (live / "scripts/netv2_ledger/host.js").write_text("live"), (live / "other.py").write_text("live"), (tmp_path / "bot/sight.pt").write_text("the live network")
    if verdict:
        (x / name).write_text(verdict + "\nnumbers\n")
    return x, n


def same_live(tmp_path, other=()):
    """the real comparison; what each program searches is made up, and `other` requests come out differently in the trial's"""
    real = (HARM.parents[0] / "netv2_deduce/same_live.py").read_text()
    fake = f"def main(net, arms, arm, requests, out, count=40):\n    trial = Path.cwd().parent.name == 'trial'\n    assert arm == 'live' and 'deduce' in json.loads(Path(arms).read_text())\n    Path(out).write_text(json.dumps([[i, 'move 1', [{{'6': .5 + .001 * (trial and i in {tuple(other)!r})}}]] for i in range(40)]))\n\n\n"
    a, b = real.index("def main("), real.index("def same(")
    (tmp_path / "promote/new/same_live.py").write_text(real[:a] + fake + real[b:])


def test_deduce_is_not_ready_if_the_live_arm_changes(tmp_path):
    """Found by Codex astra, 2027-01-02: only the rehearsal asked for it, and one request of 40 with another number still gave READY."""
    cluster(tmp_path), deduce(tmp_path), same_live(tmp_path, [17])
    r, d, did = promote(tmp_path, "DEDUCE")
    assert r.returncode == 1 and not (d / "trial/READY").exists() and not (d / "trial/PARITY").exists() and "searches otherwise" in (d / "DONE").read_text() and "1 with other numbers" in (d / "DONE").read_text()


def test_deduce_with_a_program_of_its_own(tmp_path):
    cluster(tmp_path), deduce(tmp_path), same_live(tmp_path)
    r, d, did = promote(tmp_path, "DEDUCE")
    assert did == ["prepare DEDUCE 8309000", "play DEDUCE 8309000", "harm score", "test trial-4:live,deduce rough", "0"], r.stdout + r.stderr
    a, h, t = json.loads((d / "trial/arms.json").read_text()), d / "harm/new", d / "trial"
    assert a["deduce"] == a["live"] | {"deduce": True, "worlds": 62, "chunk": 62} and a["live"]["worlds"] == 64
    assert (h / "evidence.js").read_text() == "match evidence.js" and (h / "host.js").read_text() == "match host.js" and (h / "DEDUCE_WORLDS").read_text() == "62\n" and (h / "new.pt").read_text() == "the live network"
    c = t / "code"
    assert (c / "scripts/netv2_ledger/host.js").read_text() == "match host.js" and (c / "scripts/netv2_deduce/evidence.js").read_text() == "match evidence.js" and (c / "other.py").read_text() == "live"
    assert not list(c.rglob("damage.py")), "the network code stays the live bot's"
    assert subprocess.run(["md5sum", "--quiet", "-c", "../repo.md5"], cwd=c).returncode == 0 and (t / "READY").read_text().startswith("DEDUCE deduce ")
    assert (t / "PARITY").read_text().strip() == hashlib.sha256((t / "repo.md5").read_bytes()).hexdigest()
    assert promote(tmp_path, "DEDUCE")[2] == did, "nothing twice"


@pytest.mark.parametrize(("verdict", "name", "done"), [("UNDECIDED", "RESULT.txt", "the match does not ask for more"), ("CLOSED FOR BUDGET (says nothing about whether it works)", "LOOK1.txt", "the match does not ask for more"), ("CONTINUE", "LOOK1.txt", None), (None, None, None)])
def test_deduce_without_a_win(tmp_path, verdict, name, done):
    cluster(tmp_path), deduce(tmp_path, verdict, name)
    r, d, did = promote(tmp_path, "DEDUCE")
    assert r.returncode == 0 and did == [] and ((d / "DONE").read_text() == done + "\n" if done else not (d / "DONE").exists() and not (d / "VERDICT.txt").exists())


@pytest.mark.parametrize(("file", "says"), [("promote/deduce-new/evidence.js", "not what was checked"), ("deduce-match/code/scripts/netv2_ledger/host.js", "host.js is not the match's"), ("deduce-match/code/src/porygon/v2/model.py", "model.py is not the match's"), ("deduce-match/code/scripts/netv2_ledger/DEDUCE_WORLDS", "no measured number of worlds")])
def test_deduce_with_another_program_stops(tmp_path, file, says):
    cluster(tmp_path), deduce(tmp_path)
    (tmp_path / file).write_text("" if "WORLDS" in file else "changed")
    r, d, did = promote(tmp_path, "DEDUCE")
    assert r.returncode == 1 and did == [] and says in (d / "DONE").read_text()


@pytest.mark.parametrize(("how", "last", "done"), [({"match": "RETAIN"}, "match challenger sight", "the match does not ask for more"), ({"harm": "STOP"}, "harm score", "stopped by the check for harm"),
                                                   ({"games": False}, "play MAIN7085 8303000", "FAILED: Foul Play: FAILED one"), ({"clean": False}, "1", "FAILED: the trial's program is not clean: NOT COMPLETE, nothing left behind")])
def test_every_other_end_stops_there(tmp_path, how, last, done):
    cluster(tmp_path, **how)
    r, d, did = promote(tmp_path, "MAIN7085")
    assert did[-1] == last and (d / "DONE").read_text() == done + "\n" and not (d / "trial/READY").exists()
    assert promote(tmp_path, "MAIN7085")[2] == did, "and nothing is tried again"


def test_games_that_were_broken_off_are_not_played_again(tmp_path):
    cluster(tmp_path)
    h = tmp_path / "promote/MAIN7085/harm"
    (h / "runs").mkdir(parents=True), (h / "REGISTRATION.sha256").touch(), (h / "STATUS").write_text("one/new: 504 games\n")
    r, d, did = promote(tmp_path, "MAIN7085")
    assert r.returncode == 1 and did == ["match challenger sight"] and "broken off" in (d / "DONE").read_text()
