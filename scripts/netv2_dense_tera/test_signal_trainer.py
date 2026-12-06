from pathlib import Path

import pytest

from signal_trainer import confirmed, find_trainers


def process(root, pid, job="123", lineage="G9P4", module="porygon.v2.train"):
    path = root / str(pid)
    path.mkdir()
    argv = ["python", "-u", "-m", module, "--run-dir", "/common/default",
            "--run-dir", f"/tmp/ws-netv2-{job}/run/{lineage}"]
    (path / "cmdline").write_bytes("\0".join(argv).encode() + b"\0")
    (path / "environ").write_bytes(f"SLURM_JOB_ID={job}\0".encode())


def test_only_exact_job_module_and_final_run_dir_match(tmp_path):
    process(tmp_path, 10)
    process(tmp_path, 11, job="456")
    process(tmp_path, 12, lineage="DTE")
    process(tmp_path, 13, module="another.porygon.v2.train")
    assert find_trainers(123, tmp_path) == [dict(pid=10, run_dir="/tmp/ws-netv2-123/run/G9P4")]
    assert confirmed(123, 10, tmp_path)["pid"] == 10
    with pytest.raises(RuntimeError):
        confirmed(123, 11, tmp_path)


def test_missing_or_multiple_trainers_refuse_signal_target(tmp_path):
    with pytest.raises(RuntimeError):
        confirmed(123, proc=tmp_path)
    process(tmp_path, 10)
    process(tmp_path, 11)
    with pytest.raises(RuntimeError):
        confirmed(123, 10, tmp_path)
