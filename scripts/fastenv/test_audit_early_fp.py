import json

import pytest

from audit_early_fp import compare


def write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def fixture(root, defect):
    for arm in (1, 2):
        path = root / f"arm-{arm}/block-1"
        path.mkdir(parents=True)
        battles, results = [], []
        for pair in (0, 1):
            a = [{"species": f"a{i}", "item": "test"} for i in range(6)]
            b = [{"species": f"b{i}", "item": "test"} for i in range(6)]
            if defect == "different full teams" and arm == 2:
                a[0]["item"] = "different"
            for game, (t1, t2) in enumerate(((a, b), (b, a))):
                room = f"room-{arm}-{pair}-{game}"
                winner = "pa" if arm == 2 else "fp"
                battles.append(dict(roomid=room, pair=pair, game=game, p1="pa", p2="fp",
                                    winner=winner, p1team=t1, p2team=t2))
                results.append(dict(battle=room, status="win" if arm == 2 else "loss",
                                    player="pa", opponent="fp"))
        if defect == "missing game" and arm == 2:
            battles.pop()
        if defect == "bad client" and arm == 2:
            results[-1]["status"] = "loss"
        write(path / "battles.jsonl", battles)
        write(path / "results.jsonl", results)
        (path / "ITERS_OK").write_text("all iteration counts OK (N 12, decisions 6)")
        if arm == 2:
            write(path / "gate.jsonl", [{"turn": 16 if defect == "late search" else 15, "override": True}])


def test_paired_contrast_and_smoke(tmp_path):
    fixture(tmp_path, None)
    a = compare(tmp_path, 2, 1, 15)
    assert a["early_minus_raw"] == 1 and a["ci95"] == [1, 1]
    assert "early_minus_raw" not in compare(tmp_path, 2, 1, 15, smoke=True)


@pytest.mark.parametrize("defect", ["different full teams", "missing game", "bad client", "late search"])
def test_reject_invalid_results(tmp_path, defect):
    fixture(tmp_path, defect)
    with pytest.raises(ValueError):
        compare(tmp_path, 2, 1, 15)


def test_read_search_h2h_block(tmp_path):
    from audit_search_upgrade import compare as search_upgrade

    fixture(tmp_path, None)
    d = tmp_path / "arm-1/block-1"
    rows = [json.loads(line) for line in (d / "results.jsonl").read_text().splitlines()]
    for row in rows:
        row["a"] = row.pop("player")
        row["b"] = row.pop("opponent")
    write(d / "results.jsonl", rows)
    (d / "ITERS_OK").unlink()
    stats = {"searched": 5, "fallbacks": 0, "decisions": 10}
    summary = {"seconds": 10, "search_stats_a": stats.copy(), "search_stats_b": stats.copy()}
    (d / "summary.json").write_text(json.dumps(summary))
    assert search_upgrade(tmp_path, 2, 1, False)["decision"] == "KEEP"
    summary["search_stats_b"]["fallbacks"] = 1
    (d / "summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="side b"):
        search_upgrade(tmp_path, 2, 1, True)
