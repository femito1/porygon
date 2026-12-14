"""Compare eager and deferred metrics on identical PPO updates from a v2 fixture."""

import argparse
from collections import defaultdict
import json
import math
from statistics import median
import time

import numpy as np
import torch

from porygon.v2.model import load
from porygon.v2.train import parse_args, ppo_update
from scripts.profile_v2_update import synthetic_rollout


def verify_state(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            verify_state(left[key], right[key])
    elif isinstance(left, list):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            verify_state(a, b)
    else:
        assert left == right


def main():
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("fixture")
    options.add_argument("checkpoint")
    options.add_argument("--device", default="cuda")
    options.add_argument("--n", type=int, default=40960)
    options.add_argument("--batch", type=int, default=4096)
    options.add_argument("--micro-batch", type=int, default=2048)
    options.add_argument("--epochs", type=int, default=3)
    options.add_argument("--pairs", type=int, default=5)
    options.add_argument("--profile", action="store_true")
    options.add_argument("--compile-damage", action="store_true")
    options.add_argument("--deterministic-parity", action="store_true",
                         help="require deterministic kernels for parity, then time with normal settings")
    options.add_argument("--decoupled", action="store_true")
    options.add_argument("--no-bf16", action="store_true")
    opts = options.parse_args()
    if opts.n < 2 or opts.batch < 2 or min(opts.micro_batch, opts.epochs, opts.pairs) < 1:
        options.error("Need positive counts and at least two samples per batch and rollout")

    device = torch.device(opts.device)
    cuda = device.type == "cuda"
    amp = cuda and not opts.no_bf16
    torch.set_float32_matmul_precision("high")
    net = load(opts.checkpoint, device)
    if opts.compile_damage:
        net.compile_damage()
    base = {k: v.detach().clone().cpu() for k, v in net.state_dict().items()}
    data = synthetic_rollout(opts.fixture, opts.n, net.gen, np.random.default_rng(8264901))
    data["opp_cls"] = np.where(data["aux_opp_target"].sum(-1) > 0, data["aux_opp_target"].argmax(-1), -1)
    args = parse_args([
        "--format", f"gen{net.gen}randombattle", "--batch-size", str(opts.batch),
        "--micro-batch", str(opts.micro_batch), "--n-epochs", str(opts.epochs), "--lr", "7e-5",
        *(["--decoupled"] if opts.decoupled else []),
    ])

    def run(deferred, seed, measure=False, profile_update=False):
        net.load_state_dict(base)
        opt = torch.optim.AdamW(net.param_groups(args.weight_decay), lr=args.lr, eps=1e-5, fused=cuda)
        args.defer_update_metrics = deferred
        torch.manual_seed(seed)
        if cuda:
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        if profile_update:
            from torch.profiler import ProfilerActivity, profile
            with profile(activities=[ProfilerActivity.CPU]) as prof:
                metrics = ppo_update(net, opt, data, args, device, amp, measure)
            count = next((event.count for event in prof.key_averages()
                          if event.key == "aten::_local_scalar_dense"), 0)
        else:
            metrics = ppo_update(net, opt, data, args, device, amp, measure)
            count = None
        if cuda:
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        return elapsed, metrics, opt.state_dict(), count

    if opts.deterministic_parity:
        torch.use_deterministic_algorithms(True)
    _, metrics, opt_state, _ = run(False, 8264901, measure=True)
    state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    _, other, other_opt, _ = run(True, 8264901, measure=True)
    verify_state(state, net.state_dict())
    verify_state(opt_state, other_opt)
    assert metrics.keys() == other.keys()
    for k, v in metrics.items():
        if k.startswith("perf/"):
            continue
        assert v == other[k] or (math.isnan(v) and math.isnan(other[k])), (k, v, other[k])
    del state, opt_state, other_opt
    if opts.deterministic_parity:
        torch.use_deterministic_algorithms(False)
        # Switching kernel modes can invalidate compilation and allocator caches.
        run(False, 8264901)
        run(True, 8264901)

    times = defaultdict(list)
    for pair in range(opts.pairs):
        for deferred in (False, True) if pair % 2 == 0 else (True, False):
            seconds, _, _, _ = run(deferred, 8264902 + pair)
            times["deferred" if deferred else "eager"].append(seconds)
    result = {
        "platform": torch.cuda.get_device_name(device) if cuda else "CPU",
        "torch": torch.__version__, "bf16": amp, "decoupled": opts.decoupled,
        "compiled_damage": opts.compile_damage, "deterministic_parity": opts.deterministic_parity,
        "transitions": opts.n, "epochs": opts.epochs, "batch": opts.batch, "micro_batch": opts.micro_batch,
        "identical_model_optimizer_and_diagnostic_metrics": True,
        "seconds": dict(times),
        "median_paired_eager_over_deferred": median(
            a / b for a, b in zip(times["eager"], times["deferred"], strict=True)),
    }
    if opts.profile:
        result["local_scalar_dense"] = {
            name: run(deferred, 8264901, profile_update=True)[-1]
            for name, deferred in (("eager", False), ("deferred", True))
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
