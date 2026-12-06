"""Bounded real Trainer update/save/resume check; never a strength trial."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time

PARENT_SHA = "ed848b4f3d7d643763c8804894c5d72ea035733e420caa5c8931bb949261a4b3"


def recipe_args(saved, parent, root, dense, seed):
    from porygon.v2.train import parse_args

    args = parse_args([])
    for key, value in saved.items():
        if hasattr(args, key):
            setattr(args, key, value)
    for key in ("anchor", "kl_anchor", "kl_monitor"):
        value = getattr(args, key)
        setattr(args, key, Path(value) if value else None)
    args.frozen = [Path(p) for p in args.frozen]
    for key, value in dict(resume=parent, run_dir=root, pool_dir=root.parent / "pool",
                           dense_tera_targets=dense, seed=seed, reset_optimizer=False,
                           fastenv_workers=2, fastenv_battles=16, snapshot_cache=4,
                           snapshot_cache_cpu=0, stacked_opp=False, compile=False,
                           grad_ratio_every=0, eval_battles=0, eval_async=False,
                           max_updates=1, max_hours=0.1, device="cuda", threads=1).items():
        setattr(args, key, value)
    return args


def child(parent, root, dense, seed):
    import torch
    from porygon.v2.train import Trainer

    ck = torch.load(parent, map_location="cpu", weights_only=False)
    assert "optimizer" in ck and ck["optimizer"]["state"], "missing Adam state"
    args = recipe_args(ck["args"], parent, root, dense, seed)
    for key, expected in dict(collector="fastenv", no_overlap=True, no_bf16=True,
                              decoupled=False, rollout=40960, batch_size=4096,
                              micro_batch=2048, n_epochs=3, lr=7e-5,
                              cooldown_start=None).items():
        assert getattr(args, key) == expected, f"unexpected parent recipe: {key}"
    args.total_steps = ck["counters"]["steps"] + 10 * args.rollout
    trainer = Trainer(args)
    before = dict(trainer.counters)
    assert before == ck["counters"], "counter restoration mismatch"
    torch.testing.assert_close(trainer.net.state_dict(), ck["state_dict"], rtol=0, atol=0,
                               check_device=False)
    torch.testing.assert_close(trainer.opt.state_dict(), ck["optimizer"], rtol=0, atol=0,
                               check_device=False)
    trainer.run()
    final = torch.load(root / "final_model.pt", map_location="cpu", weights_only=False)
    assert not (root / "GUARD_TRIPPED").exists() and not (root / "POOL_ALARM").exists()
    assert final["args"]["dense_tera_targets"] is dense
    assert final["counters"]["updates"] == before["updates"] + 1
    assert final["counters"]["steps"] >= before["steps"] + args.rollout
    assert all(torch.isfinite(v).all() for v in final["state_dict"].values()
               if v.is_floating_point())
    assert any(not torch.equal(v, ck["state_dict"][k])
               for k, v in final["state_dict"].items()), "no learned weight change"
    for state in final["optimizer"]["state"].values():
        assert all(torch.isfinite(v).all() for v in state.values() if torch.is_tensor(v))
    (root / "CHECK.json").write_text(json.dumps(dict(dense=dense, seed=seed,
        before=before, after=final["counters"], status="UPDATE-RESUME-CHECK-PASS"), indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--dense", action="store_true")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.child:
        child(args.parent, args.out, args.dense, args.seed)
        return
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("Run only in an allocated Slurm job")
    def interrupted(signum, frame):
        raise TimeoutError(f"driver interrupted by signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    with args.parent.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == PARENT_SHA
    args.out.mkdir()  # never overwrite a previous attempt
    records = []
    started = time.monotonic()
    try:
        for arm, dense in (("control", False), ("treatment", True)):
            pool = args.out / arm / "pool"
            pool.mkdir(parents=True)
            shutil.copyfile(args.parent, pool / "03935015913.pt")
            parent = args.parent
            for stage, seed in (("initial", 82635061), ("resumed", 82635062)):
                root = args.out / arm / stage
                cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--child",
                       "--parent", str(parent), "--out", str(root), "--seed", str(seed)]
                if dense:
                    cmd.append("--dense")
                (args.out / "STATUS").write_text(f"{arm} {stage}\n")
                (args.out / arm / f"{stage}-command.json").write_text(json.dumps(cmd) + "\n")
                t0 = time.monotonic()
                with (args.out / arm / f"{stage}.log").open("w") as log:
                    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                            start_new_session=True)
                    try:
                        rc = proc.wait(timeout=390)
                        if rc:
                            raise subprocess.CalledProcessError(rc, cmd)
                    except BaseException:
                        try:
                            os.killpg(proc.pid, signal.SIGTERM)
                            proc.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            os.killpg(proc.pid, signal.SIGKILL)
                            proc.wait()
                        except ProcessLookupError:
                            pass
                        raise
                record = json.loads((root / "CHECK.json").read_text())
                record.update(arm=arm, stage=stage, wall_s=time.monotonic() - t0)
                records.append(record)
                parent = root / "final_model.pt"
        (args.out / "summary.json").write_text(json.dumps(dict(records=records,
            wall_s=time.monotonic() - started, strength_claim=False), indent=2) + "\n")
        (args.out / "VERDICT.txt").write_text("ENGINEERING-PASS; no strength claim\n")
        (args.out / "STATUS").write_text("COMPLETE\n")
    except BaseException as error:
        (args.out / "FAILED").write_text(f"{type(error).__name__}: {error}\n")
        (args.out / "STATUS").write_text("FAILED\n")
        raise


if __name__ == "__main__":
    main()
