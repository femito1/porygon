"""scripts/slurm_train_v2.sbatch on a full shared disk: on 2026-12-28 a successor died at the first line that the disk refused, and with it the change of the main training that was planned for its start.
Everything around the script is a stand-in (trainer, servers, Slurm); the full disk is /dev/full for what the script says and a `head` that fails for the room test."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts/slurm_train_v2.sbatch"
LOG_PIPE = SCRIPT.parent / "pkmnbot/log_pipe.py"


def job(tmp_path, script=SCRIPT, full_for=0, log_pipe=LOG_PIPE):
    root, bin_, tmp = tmp_path / "root", tmp_path / "bin", tmp_path / "tmp"
    for d in (root / "logs", root / "scripts", root / "src", root / "pokemon-showdown", bin_, tmp):
        d.mkdir(parents=True)
    (root / "pokemon-showdown/package.json").write_text("{}")

    def tool(path, text):
        path.write_text("#!/bin/bash\n" + text)
        path.chmod(0o755)
    tool(root / "scripts/start_servers.sh", "exit 0")
    for name in ("squeue", "sbatch", "scontrol", "srun", "pkill"):
        tool(bin_ / name, "exit 0")
    tool(bin_ / "head", f'''if [ "$1" = -c ]; then echo x >> {tmp_path}/tries; [ $(wc -l < {tmp_path}/tries) -gt {full_for} ] || exit 1; fi; exec /usr/bin/head "$@"''')
    tool(bin_ / "python", f'''case "$*" in
 *torch.__file__*) echo {tmp};;
 *"import torch, porygon"*) echo cuda ok;;
 *porygon.v2.train*) while [ $# -gt 0 ]; do [ "$1" != --run-dir ] || d=$2; shift; done; echo trained; echo "steps 1,000 (+1)" > $d/train.log; echo model > $d/final_model.pt;;
 *) exec {sys.executable} "$@";; esac''')
    env = {"PATH": f"{bin_}:/usr/bin:/bin", "HOME": str(tmp_path), "USER": "nobody", "SLURM_SUBMIT_DIR": str(root), "SLURM_JOB_ID": "77", "SLURM_JOB_NAME": "t", "SLURM_JOB_PARTITION": "p", "TMPDIR": str(tmp),
           "PY": str(bin_ / "python"), "NODE_BIN": str(bin_), "MIN_CORES": "1", "LOG_PIPE": str(log_pipe), "LOG_WAIT": "0.2", "ROOM_WAIT": "0.2", "ROOM": "4096"}
    with open("/dev/full", "w") as full:
        r = subprocess.run(["bash", str(script), "r"], env=env, stdout=full, stderr=full, timeout=60)
    log = root / "logs/slurm-77.out"
    return r.returncode, log.read_text() if log.exists() else "", list(root.glob("runs/r/*-77/final_model.pt"))


@pytest.mark.skipif(not os.path.exists("/dev/full"), reason="needs /dev/full")
def test_refused_output_does_not_end_the_job(tmp_path):
    code, log, model = job(tmp_path)
    assert code == 0 and len(model) == 1
    assert "pre-read the large shared libraries" in log and "run r job 77" in log


@pytest.mark.skipif(not os.path.exists("/dev/full"), reason="needs /dev/full")
def test_waits_for_room(tmp_path):
    code, log, model = job(tmp_path, full_for=3)
    assert code == 0 and len(model) == 1 and "the shared disk is full: waiting" in log
    assert len((tmp_path / "tries").read_text().split()) == 4


@pytest.mark.skipif(not os.path.exists("/dev/full"), reason="needs /dev/full")
def test_without_the_helper_it_dies_as_before(tmp_path):
    """What happened: the stand-ins reproduce it, so the tests above mean something."""
    code, _, model = job(tmp_path, log_pipe=tmp_path / "missing.py")
    assert code != 0 and not model
