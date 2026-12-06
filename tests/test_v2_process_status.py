import json
from types import SimpleNamespace

import pytest

from porygon.v2 import train


@pytest.mark.parametrize("failure", [None, "init", "update"])
def test_failed_update_at_cap_cannot_look_like_a_successful_exit(tmp_path, monkeypatch, failure):
    run = tmp_path / "run"
    run.mkdir()
    status = run / "PROCESS_STATUS.json"
    status.write_text(json.dumps(dict(status="OK", counters=dict(steps=100))))
    monkeypatch.setattr(train, "parse_args", lambda _: SimpleNamespace(run_dir=run))
    monkeypatch.setattr(train.signal, "signal", lambda *args: None)

    class FakeTrainer:
        def __init__(self, args):
            assert json.loads(status.read_text())["status"] == "RUNNING"
            if failure == "init":
                raise RuntimeError("initialization failed")
            self.counters = dict(steps=99, updates=10)

        def run(self):
            self.counters["steps"] = 100  # production advances steps before the optimizer
            if failure == "update":
                raise RuntimeError("optimizer failed at the cap")
            self.counters["updates"] += 1

    monkeypatch.setattr(train, "Trainer", FakeTrainer)
    if failure:
        with pytest.raises(RuntimeError):
            train.main([])
    else:
        train.main([])
    result = json.loads(status.read_text())
    assert result["status"] == ("FAILED" if failure else "OK")
    if failure == "update":
        assert result["counters"] == dict(steps=100, updates=10)
    elif not failure:
        assert result["counters"] == dict(steps=100, updates=11)
