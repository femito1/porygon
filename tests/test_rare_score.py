"""The scorer of the raw-network matches prints a number only for exactly the registered games."""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1] / "scripts" / "netv2_rare"
PAIRS, PER, SEED = 40, 20, 5
sys.path.insert(0, str(HERE))
from score import words  # noqa: E402


def match(tmp):
    nets = {n: tmp / f"{n}.pt" for n in ("rare", "control", "opp")}
    for n, p in nets.items():
        p.write_text(n)
    sha = {n: hashlib.sha256(p.read_bytes()).hexdigest() for n, p in nets.items()}
    for arm in ("rare", "control"):
        for k in range(PAIRS // PER):
            d = tmp / "out" / arm / f"shard-{k:04d}"
            d.mkdir(parents=True)
            (d / "nets.sha256").write_text(f"{sha[arm]}\n{sha['opp']}\n" * 2)
            (d / "meta.json").write_text(json.dumps({"exp": arm, "a": f"v2:{nets[arm]},temperature=0.5", "b": f"v2:{nets['opp']},temperature=0.5", "format": "gen9randombattle", "seed": SEED, "shard": k, "first": k * PER,
                "end": (k + 1) * PER, "pairs": PER, "status": "done", "games": 2 * PER, "encoder": "v2", "max_turns": 1000, "versions": {"spd_host_sha1": "h", "spd_h2h_sha1": "p", "pokemon_showdown_commit": "c"}}))
            rows = []
            for p in range(k * PER, (k + 1) * PER):
                win = ["A", "A" if arm == "rare" and p % 4 else "B"]
                rows.append({"exp": arm, "pair": p, "seed": words(SEED, p, 0), "team_seed": [words(SEED, p, 1), words(SEED, p, 2)], "score": sum(w == "A" for w in win) / 2, "games": [{"winner": w, "void": False, "truncated": False} for w in win]})
            (d / "games.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return nets


def score(tmp, nets, *more):
    return subprocess.run([sys.executable, HERE / "score.py", tmp / "out", str(PAIRS), str(PER), str(SEED), nets["rare"], nets["control"], nets["opp"], *more], capture_output=True, text=True)


def test_the_whole_match_is_scored(tmp_path):
    nets = match(tmp_path)
    done = score(tmp_path, nets)
    assert done.returncode == 0 and "rare 87.50, control 50.00; rare - control +37.50" in done.stdout and done.stdout.endswith("PASS\n")
    assert score(tmp_path, nets, "--no-rule").stdout.endswith("no rule for this one\n")


def edit(path, f):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    path.write_text("".join(json.dumps(r) + "\n" for r in f(rows)))


def change(**kw):
    return lambda rows: [{**rows[0], **kw}, *rows[1:]]


@pytest.mark.parametrize("name, f", [
    ("games.jsonl", lambda rows: rows[1:]), ("games.jsonl", lambda rows: rows + rows[:1]), ("games.jsonl", change(exp="other")), ("games.jsonl", change(score=0.0)), ("games.jsonl", change(team_seed=[99])), ("games.jsonl", lambda rows: [rows[0], {**rows[1], "seed": rows[0]["seed"]}, *rows[2:]]),
    ("games.jsonl", lambda rows: [{**r, "seed": words(SEED + 1, r["pair"], 0)} for r in rows]),
    ("games.jsonl", lambda rows: [{**rows[0], "games": rows[0]["games"][:1]}, *rows[1:]]),
    ("games.jsonl", lambda rows: [{**r, "score": 0.5, "games": [{"winner": "tie", "void": True, "truncated": False}] * 2} for r in rows]),
    ("meta.json", change(seed=6)), ("meta.json", change(b="v2:other.pt,temperature=0.5")), ("meta.json", change(status="running")), ("meta.json", change(versions={"spd_host_sha1": "x", "spd_h2h_sha1": "p", "pokemon_showdown_commit": "c"})),
    ("nets.sha256", None), ("", None)])
def test_no_number_for_anything_else(tmp_path, name, f):
    nets, d = match(tmp_path), tmp_path / "out" / "rare" / "shard-0001"
    if not name:
        d.rename(tmp_path / "gone")
    elif f is None:
        nets["rare"].write_text("another net")
    else:
        edit(d / name, f)
    done = score(tmp_path, nets)
    assert done.returncode == 1 and "NOT SCORED" in done.stderr and not done.stdout


def test_the_launcher_holds_the_hash_of_this_scorer_and_hides_win_rates():
    text = (HERE / "eval.sh").read_text()
    assert re.search(r'score\.py"\)" = ([0-9a-f]{64})', text)[1] == hashlib.sha256((HERE / "score.py").read_bytes()).hexdigest()
    cut = re.search(r"sed '(s/A win.*?)'", text)[1]
    line = "shard 0: A win rate 76.0% ± 5.8% (pair-mean 95% interval, 100 pairs = 200 games; naive ±5.9%; 0 ties); 200 games in 13 s"
    assert subprocess.run(["sed", cut], input=line, capture_output=True, text=True).stdout == "shard 0: (win rate withheld); 200 games in 13 s"


def test_the_seeds_are_those_of_the_simulator():
    """spd_host.js itself, run by node"""
    js = (HERE.parent / "wsp" / "spd_host.js").read_text()
    body = js[js.index("const M64"):js.index("let PAIRS")]
    want = json.loads(subprocess.run(["node", "-e", body + "console.log(JSON.stringify([[121820, 0, 0], [121820, 19999, 2], [121821, 777, 1]].map(x => seedWords(...x))))"], capture_output=True, text=True, check=True).stdout)
    assert want == [words(121820, 0, 0), words(121820, 19999, 2), words(121821, 777, 1)]
