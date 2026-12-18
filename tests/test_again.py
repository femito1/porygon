import hashlib
import json

import numpy as np
import pytest

from scripts.netv2_again import score
from scripts.netv2_again.measure import resume


def test_shrink_uses_full_precision(monkeypatch):
    monkeypatch.setattr(score, "DRAWS", 40)
    row = [np.array(x) for x in ([50, 49.498], [50, 51], [0, 1], [0, .270429])]
    mean, low, _ = score.analyse([row] * 20, list(range(20)))
    assert mean[0] == pytest.approx(.6352145)
    assert low[6] > score.LINE


def test_selective_lost_worlds_can_change_verdict(monkeypatch):
    monkeypatch.setattr(score, "DRAWS", 200)
    row = [np.array(x) for x in ([50, 49.9], [50, 49.9], [0, 1.2], [0, 1.2])]
    zero = [np.array(x) for x in ([50, 49.9], [50, 49.9], [0, 0], [0, 0])]
    games = list(range(1250))
    _, low, high = score.analyse([row] * 400 + [zero] * 850, games, lost=[[0, 0, 1, 1]] * 400 + [[0, 0, 0, 0]] * 850)
    assert low[0] > score.LINE
    assert low[6] < score.LINE < high[7]


def test_scorer_requires_the_registered_worker_games(tmp_path):
    names = ["a", "b", "c", "d", "e"]
    frozen = {"games": len(names), "list": hashlib.sha256("\n".join(names).encode()).hexdigest()}
    paths = [tmp_path / f"{i}.jsonl" for i in range(score.WORKERS)]
    for i, path in enumerate(paths):
        rows = [{"kind": "config", "worker": i, **frozen}] + [{"game": n} for n in names[i::score.WORKERS]]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert len(score.read_rows(paths, names, frozen)) == len(names)
    paths[0].write_text(paths[0].read_text().replace('"e"', '"b"'))
    with pytest.raises(ValueError, match="every assigned game"):
        score.read_rows(paths, names, frozen)


def test_resume_discards_only_the_interrupted_row(tmp_path):
    path = tmp_path / "worker.jsonl"
    config = {"kind": "config"}
    assert resume(path, config, ["a", "b"]) == set()
    with path.open("a") as f:
        f.write('{"game": "a"}\n{"game": "b"')
    assert resume(path, config, ["a", "b"]) == {"a"}
    assert path.read_text().endswith('{"game": "a"}\n')
    with pytest.raises(ValueError, match="different settings"):
        resume(path, {**config, "seed": 3}, ["a", "b"])
