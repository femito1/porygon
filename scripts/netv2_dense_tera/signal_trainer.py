"""Probe, then SIGINT exactly one owned G9-P4 trainer in a specified allocation."""
import json
import os
from pathlib import Path
import signal
import sys


def find_trainers(job, proc=Path("/proc")):
    matches = []
    for path in proc.glob("[0-9]*"):
        try:
            if path.stat().st_uid != os.getuid():
                continue
            argv = path.joinpath("cmdline").read_bytes().decode().split("\0")
            if not any(argv[i:i+2] == ["-m", "porygon.v2.train"] for i in range(len(argv)-1)):
                continue
            env = path.joinpath("environ").read_bytes().split(b"\0")
            if f"SLURM_JOB_ID={job}".encode() not in env:
                continue
            dirs = [argv[i+1] for i in range(len(argv)-1) if argv[i] == "--run-dir"]
            if dirs and dirs[-1].endswith(f"/ws-netv2-{job}/run/G9P4"):
                matches.append(dict(pid=int(path.name), run_dir=dirs[-1]))
        except (OSError, UnicodeError):
            continue
    return matches


def confirmed(job, pid=None, proc=Path("/proc")):
    matches = find_trainers(job, proc)
    if len(matches) != 1 or (pid is not None and matches[0]["pid"] != pid):
        raise RuntimeError("expected exactly the previously probed owned G9-P4 trainer")
    return matches[0]


if __name__ == "__main__":
    job = int(sys.argv[1])
    pid = int(sys.argv[2]) if len(sys.argv) == 3 else None
    match = confirmed(job, pid)
    if pid is not None:
        os.kill(pid, signal.SIGINT)
    print(json.dumps(dict(**match, job=job, action="SIGINT" if pid is not None else "PROBE")))
