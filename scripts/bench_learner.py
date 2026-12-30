"""One PPO update on a graphics card, eager and with the transformer blocks compiled: where the learner's time goes.

    python scripts/bench_learner.py FIXTURE_DIR [--n 12288] [--batch 2048] [--profile]

The rows are a gen 9 fixture's real observations (scripts/profile_v2_update.py), one epoch, fp32 as in the main training.
Order eager, compiled, compiled, eager; the first update of each block is not counted. --profile: also the kernels and
the waits (aten::item, _local_scalar_dense) of one eager update."""

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from profile_v2_update import synthetic_rollout  # noqa: E402

from porygon.v2.model import Net  # noqa: E402
from porygon.v2.train import parse_args, ppo_update  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("fixture")
    p.add_argument("--n", type=int, default=12288)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--updates", type=int, default=3)
    p.add_argument("--device", default="cuda")
    p.add_argument("--profile", action="store_true")
    a = p.parse_args()
    dev = torch.device(a.device)
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    args = parse_args(["--format", "gen9randombattle", "--n-epochs", "1", "--batch-size", str(a.batch), "--no-bf16"])
    data = synthetic_rollout(a.fixture, a.n, 9, np.random.default_rng(0))
    torch.manual_seed(0)
    start = Net(9, n_layers=4, ffn_mult=1).to(dev).train()
    nets, opts = {}, {}
    for kind in ("eager", "compiled"):
        net = copy.deepcopy(start)
        if dev.type == "cuda":
            net.compile_damage()
        if kind == "compiled":
            for b in net.blocks:
                b.forward = torch.compile(b.forward, dynamic=True)
        nets[kind], opts[kind] = net, torch.optim.AdamW(net.param_groups(args.weight_decay), lr=args.lr, eps=1e-5, fused=dev.type == "cuda")
    ms = {k: [] for k in nets}
    for kind in ("eager", "compiled", "compiled", "eager"):
        for u in range(1 + a.updates):
            torch.manual_seed(u)
            sync()
            t = time.perf_counter()
            st = ppo_update(nets[kind], opts[kind], data, args, dev, False, False)
            sync()
            dt = time.perf_counter() - t
            if u:
                ms[kind].append(dt)
        print(f"{kind:9s} {1e3 * dt / (a.n / a.batch):7.1f} ms a step of {a.batch}, {a.n / dt:6.0f} rows/s, loss {st['loss/total']:.5f}", flush=True)
    r = {k: a.n / np.median(v) for k, v in ms.items()}
    print(f"LEARNER eager {r['eager']:.0f} rows/s, compiled blocks {r['compiled']:.0f} rows/s, {r['compiled'] / r['eager']:.3f}x")
    if a.profile:
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            ppo_update(nets["eager"], opts["eager"], data, args, dev, False, False)
            sync()
        ka = prof.key_averages()
        for sort in ("self_cuda_time_total", "self_cpu_time_total"):
            print(ka.table(sort_by=sort, row_limit=18, max_name_column_width=60))


if __name__ == "__main__":
    main()
