import copy

import pytest

from audit_h2h import audit_records, seed_words


def record(pair):
    return dict(exp="expected", pair=pair, seed=seed_words(1, pair, 0), team_seed=[seed_words(1, pair, i) for i in (1, 2)], score=.75, games=[
        dict(winner="A", void=False, truncated=False),
        dict(winner="tie", void=False, truncated=False)])


def test_fixed_range_and_score():
    result = audit_records([record(0), record(1)], 2, "expected")
    assert result["status"] == "COMPLETE" and result["pair_mean"] == .75
    assert result["complete_pairs"] == 2 and result["completed_games"] == 4


def test_resume_shard_requires_its_exact_absolute_range():
    assert audit_records([record(400), record(401)], 2, "expected", 400)["status"] == "COMPLETE"
    assert audit_records([record(0), record(1)], 2, "expected", 400)["status"] != "COMPLETE"


def test_duplicate_seed_inputs_cannot_masquerade_as_distinct_pairs():
    rows = [record(0), record(1)]
    rows[1]["seed"] = rows[0]["seed"]
    assert audit_records(rows, 2, "expected")["status"] != "COMPLETE"
    with pytest.raises(ValueError):
        seed_words(82637061, 0, 0)


def test_seed_mapping_matches_actual_javascript_implementation():
    import json, shutil, subprocess
    from pathlib import Path
    node = shutil.which("node")
    if not node:
        pytest.skip("Node unavailable")
    host = (Path(__file__).resolve().parents[1] / "wsp" / "spd_host.js").read_text()
    pure = host[host.index("const M64 ="):host.index("let PAIRS =")]
    actual = subprocess.check_output([node, "-e", pure + "console.log(JSON.stringify([0,1,7999].map(p=>[0,1,2].map(w=>seedWords(8263706,p,w)))))"], text=True)
    assert json.loads(actual) == [[seed_words(8263706, p, w) for w in range(3)] for p in (0, 1, 7999)]


@pytest.mark.parametrize("rows", [[record(0)], [record(1), record(2)], [record(0), record(0)]])
def test_missing_boundary_and_duplicate_pairs_never_pass(rows):
    assert audit_records(rows, 2, "expected")["status"] != "COMPLETE"


@pytest.mark.parametrize("mutation", ["score", "void", "truncated", "winner", "exp", "missing_game"])
def test_bad_records_never_pass(mutation):
    rows = [record(0), copy.deepcopy(record(1))]
    if mutation in ("void", "truncated"):
        rows[1]["games"][0][mutation] = True
    elif mutation == "winner":
        rows[1]["games"][0]["winner"] = "unknown"
    elif mutation == "missing_game":
        rows[1]["games"].pop()
    else:
        rows[1][mutation] = 0 if mutation == "score" else "another-experiment"
    assert audit_records(rows, 2, "expected")["status"] != "COMPLETE"
