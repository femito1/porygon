"""Exercise the real evaluation driver without a GPU or simulated battles."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

STUB = '''import argparse, json, os, pathlib, sys
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]))
from scripts.netv2_dense_tera.audit_h2h import seed_words
def exp_id(a,b,fmt,seed): return str(seed)
if __name__ == "__main__":
 p=argparse.ArgumentParser(); p.add_argument("cmd"); p.add_argument("--pairs",type=int)
 p.add_argument("--shard",type=int); p.add_argument("--seed",type=int); p.add_argument("--out")
 p.add_argument("--a"); p.add_argument("--b"); a,_=p.parse_known_args()
 assert "temperature=0.5" in a.a and "temperature=0.5" in a.b
 d=pathlib.Path(a.out); d.mkdir(parents=True,exist_ok=True)
 n=a.pairs-(1 if os.environ.get("DTT_TEST_DROP_PAIR") and a.pairs==400 else 0)
 with (d/f"shard-{a.shard:04d}.jsonl").open("w") as f:
  for i in range(n):
   pid=a.shard*a.pairs+i
   json.dump(dict(exp=str(a.seed),pair=pid,seed=seed_words(a.seed,pid,0),team_seed=[seed_words(a.seed,pid,w) for w in (1,2)],score=.5,games=[
     dict(winner="tie",void=False,truncated=False),dict(winner="tie",void=False,truncated=False)]),f); f.write("\\n")
 (d/f"shard-{a.shard:04d}.meta.json").write_text(json.dumps(dict(status="done",exp=str(a.seed),seed=a.seed,format="gen9randombattle",pairs=a.pairs,first=a.shard*a.pairs,end=(a.shard+1)*a.pairs)))
'''


@pytest.mark.parametrize("drop_pair", [False, True])
def test_driver_requires_all_pairs_before_verdict(tmp_path, drop_pair):
    d = tmp_path / "experiment"
    code = d / "code"
    (code / "scripts" / "wsp").mkdir(parents=True)
    (code / "scripts" / "netv2_dense_tera").mkdir()
    (code / "scripts" / "research").mkdir()
    (code / "scripts" / "wsp" / "spd_h2h.py").write_text(STUB)
    shutil.copyfile(HERE / "audit_h2h.py", code / "scripts" / "netv2_dense_tera" / "audit_h2h.py")
    shutil.copyfile(ROOT / "scripts" / "research" / "audit_fixed_benchmark.py",
                    code / "scripts" / "research" / "audit_fixed_benchmark.py")
    code_manifest = []
    for path in sorted(code.rglob("*.py")):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        code_manifest.append(f"{digest}  {path.relative_to(d)}\n")
    (d / "CODE.sha256").write_text("".join(code_manifest))
    (d / "PS_BUILD.sha256").write_text(f"{hashlib.sha256((code/'scripts/wsp/spd_h2h.py').read_bytes()).hexdigest()}  {code/'scripts/wsp/spd_h2h.py'}\n")
    (d / "PREREG.txt").write_text("fixed fixture prereg\n")
    presha = hashlib.sha256((d / "PREREG.txt").read_bytes()).hexdigest()
    finals = []
    for arm in ("E", "C"):
        target = d / arm / "final.pt"
        target.parent.mkdir()
        torch.save(dict(gen=9, counters=dict(steps=4040015913),
                        args=dict(dense_tera_targets=arm == "E"), state_dict=dict(w=torch.ones(1))), target)
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        target.chmod(0o444)
        line = f"{target} 4040015913 {digest}\n"
        (d / arm / "FINAL").write_text(line)
        finals.append(line)
    (d / "ARMS_DONE").write_text("".join(finals))
    driver = (HERE / "evaluate.sbatch").read_text().replace(
        "D=/vol/bitbucket/fr1226/porygon-ws-netv2/council/dense-tera-20261206", f"D={d}").replace(
        "PY=/vol/bitbucket/fr1226/gloria/.venv/bin/python", f"PY={sys.executable}")
    path = tmp_path / "driver.sh"
    path.write_text(driver)
    env = dict(os.environ, SLURM_JOB_ID="123456")
    if drop_pair:
        env["DTT_TEST_DROP_PAIR"] = "1"
    result = subprocess.run(["bash", str(path), presha], env=env, capture_output=True, text=True, timeout=90)
    evaluation = d / "evaluation"
    if drop_pair:
        assert result.returncode != 0 and (evaluation / "FAILED").exists()
        assert not (evaluation / "VERDICT.json").exists()
    else:
        import json
        assert result.returncode == 0, result.stderr + result.stdout
        verdict = json.loads((evaluation / "VERDICT.json").read_text())
        assert verdict["decision"] == "PARK"
        assert verdict["primary"]["complete_pairs"] == 8000
        assert verdict["primary"]["completed_games"] == 16000
        # Complete shards can be audited and reused; a completed verdict cannot rerun.
        rerun = subprocess.run(["bash", str(path), presha], env=env, capture_output=True, text=True, timeout=10)
        assert rerun.returncode != 0
