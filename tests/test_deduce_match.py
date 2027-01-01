"""The match of DEDUCE (scripts/netv2_deduce/MATCH-PREREG.md): its seeds, its two arms, its score, and the same option on the way to Foul Play and the arena."""
import gzip
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/netv2_ledger"), str(ROOT / "scripts/netv2_harm")]
import arms  # noqa: E402
import deep_tasks as T  # noqa: E402
from scripts.netv2_deduce import match_score as S  # noqa: E402
from scripts.netv2_ledger import deepplayer as D  # noqa: E402


@pytest.fixture
def worlds(monkeypatch, tmp_path):
    f = tmp_path / "DEDUCE_WORLDS"
    f.write_text("62\n")
    monkeypatch.setattr(arms, "WORLDS", f)
    for x in ("P3", "G"):
        monkeypatch.setitem(T.ARMS, f"E{x}", ("deep", T.ARMS[x][1].replace("--worlds 64", "--worlds 62") + " --deduce"))


def test_seeds_are_new_and_shared_by_both_arms():
    seeds = {(a, k): T.task(f"deduce-{a}-{k}")[1] for a in ("P3", "EP3", "G", "EG") for k in range(400)}
    assert all(seeds["P3", k] == seeds["EP3", k] and seeds["G", k] == seeds["EG", k] == seeds["P3", k] + 500 for k in range(400)) and len(set(seeds.values())) == 800
    for phase, (first, shards, _) in T.PHASES.items():
        if phase not in ("deduce", "deducesmoke"):
            assert not set(seeds.values()) & {first + d + k for k in range(shards) for d in (0, 500)}, phase
    held = {8307000, 8307500, 8308000, 8308500}
    assert not any(s + k in seeds.values() for s in held for k in range(4))


def test_the_arms_differ_in_the_option_and_the_worlds_only(worlds):
    for f in ("P3", "G"):
        a, b = T.task(f"deduce-{f}-0")[3], T.task(f"deduce-E{f}-0")[3]
        assert b[-1] == "--deduce" and [x for x in b[:-1] if x != "62"] == [x for x in a if x != "64"] and len(b) == len(a) + 1


def folder(tmp_path, better=0.0, flag=True):
    """Two shards of an arm and opponent as deep.py writes them. better: the chance that the option turns a lost game into a won one."""
    (tmp_path / "run/done").mkdir(parents=True)
    (tmp_path / "run/net.pt").write_bytes(b"net")
    net, rng = hashlib.sha256(b"net").hexdigest(), np.random.default_rng(1)
    for f in ("P3", "G"):
        for k in range(2):
            base = {f"{p}:{s}": int(rng.random() < .5) for p in range(10) for s in (0, 1)}
            for a in ("", "E"):
                _, seed, n, args = T.task(f"deduce-{a}{f}-{k}")
                c = {"kind": "config", "seed": str(seed), "pairs": str(n), "sha": net, "temperature": "0.5", "tau": "0.01", "min_prob": "0.01", "foe_worlds": "32", "deduce": "False"}
                args = list(args)
                while args:
                    key = args.pop(0)[2:].replace("-", "_")
                    c[key] = args.pop(0) if args and not args[0].startswith("--") else "True"
                    if key in ("foe_net", "other"):
                        c[f"{key}_sha"] = T.NETS[c[key]]
                if not flag:
                    c["deduce"] = "False"
                games = [{"kind": "game", "id": i, "score": max(s, int(a == "E" and rng.random() < better))} for i, s in base.items()]
                with gzip.open(tmp_path / f"run/done/deduce-{a}{f}-{k}.jsonl.gz", "wt") as out:
                    out.write("\n".join(map(json.dumps, [c, *games, {"kind": "end", "errors": 0}])))
    return tmp_path


def test_the_score(tmp_path, worlds, capsys):
    S.main(folder(tmp_path, .6), 1, {1: 2})
    said = capsys.readouterr().out
    assert said.startswith("CONTINUE\n") and "20 pairs an arm and opponent; stage 1" in said


def test_no_score_for_identical_players_or_missing_shards(tmp_path, worlds):
    with pytest.raises(AssertionError, match="arm settings|arm flags|without the option"):
        S.main(folder(tmp_path / "a", .6, flag=False), 1, {1: 2})
    with pytest.raises(AssertionError, match="both arms are the same player"):
        S.main(folder(tmp_path / "b"), 1, {1: 2})
    d = folder(tmp_path / "c", .6)
    (d / "run/done/deduce-EG-1.jsonl.gz").unlink()
    with pytest.raises(SystemExit, match="NO VERDICT: 1 of 8"):
        S.main(d, 1, {1: 2})


def test_the_player_for_foul_play_and_the_arena(worlds, tmp_path):
    p = arms.players("DEDUCE", "/bot")
    assert p["new"] == p["live"] | {"deduce": True, "worlds": 62, "chunk": 62} and "deduce" not in p["live"]
    assert arms.wrong("DEDUCE", "/bot", arms.LIVE, **p) == []
    assert "both players are the same one: nothing is compared" in arms.wrong("DEDUCE", "/bot", arms.LIVE, p["live"], p["live"])
    assert arms.wrong("DEDUCE", "/bot", "0" * 16, **p) == ["new: another network, not DEDUCE's"]
    for change in ({"deduce": False}, {"worlds": 64}, {"chunk": 64}, {"counter": True}):
        assert arms.wrong("DEDUCE", "/bot", arms.LIVE, p["live"], p["new"] | change) == ["new: not DEDUCE's search"]


def test_no_player_before_the_worlds_are_measured(tmp_path):
    r = subprocess.run([sys.executable, ROOT / "scripts/netv2_harm/arms.py", "trial", "DEDUCE", "/bot", "x", tmp_path / "t.json"], capture_output=True, text=True)
    assert (r.returncode != 0 and "not been measured" in r.stderr and not (tmp_path / "t.json").exists()) or (ROOT / "scripts/netv2_harm/DEDUCE_WORLDS").exists()


@pytest.mark.parametrize("arm", ["live", "new"])
def test_the_setting_reaches_the_simulated_worlds(monkeypatch, worlds, arm):
    """arms.py's settings -> DeepSearcher -> playouts -> what the host is asked for."""
    asked = []

    class Host:
        def call(self, op, batch):
            asked.extend((op, x) for x in batch)
            return [{"sampled": False, "reason": "enough"} for _ in batch]
    monkeypatch.setattr(D.DeepSearcher, "start", lambda self: setattr(self, "host", Host()))
    monkeypatch.setattr(D, "load", lambda *a: type("Net", (), {"eval": lambda self: self})())
    s = D.DeepSearcher(type("Net", (), {"own_tera_visible": True})(), **(arms.players("DEDUCE", "/bot")[arm] | {"device": "cpu"}))
    s.n = 1
    assert s.score("r1", 0, [(6, .6), (7, .4)], 3, D.time.monotonic() + 30) is None
    drawn = [x for op, x in asked if op == "world"]
    assert len(drawn) == (62 if arm == "new" else 64) and all(x.get("deduce", False) == (arm == "new") for x in drawn)


def test_an_old_host_is_refused(monkeypatch):
    monkeypatch.setattr(D.Path, "read_text", lambda self: "no such option here")
    with pytest.raises(RuntimeError, match="would drop the option"):
        D.DeepSearcher(None, deduce=True)


def test_the_driver_plays_what_is_registered():
    run, plan = ((ROOT / "scripts/netv2_deduce" / f).read_text() for f in ("match.sh", "MATCH-PREREG.md"))
    assert '-ge 60 ] || die' in run and "deduceall $t" in run and "fewer than 60" in plan
    for n in ("8471000", "8471500", "8471399", "8471899"):
        assert n in plan
    assert re.search(r"D - 1\.645 SE > 0", plan) and re.search(r"D \+ 1\.96 SE < 1", plan)
