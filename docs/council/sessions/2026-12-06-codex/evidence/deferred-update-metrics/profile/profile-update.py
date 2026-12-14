import faulthandler
import json
import os
from pathlib import Path
import sys
import time

faulthandler.dump_traceback_later(180, repeat=True)
import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile
from porygon.v2.model import load
from porygon.v2.train import parse_args, ppo_update
from scripts.profile_v2_update import synthetic_rollout

path = Path(sys.argv[1])
device = torch.device("cuda")
torch.set_float32_matmul_precision("high")
net = load(path / "focal.pt", device)
net.compile_damage()
args = parse_args(["--format", "gen9randombattle", "--batch-size", "4096", "--micro-batch", "2048",
                   "--n-epochs", "1", "--lr", "7e-5"])
data = synthetic_rollout(str(path / "docs/council/sessions/2026-12-06-codex/evidence/deferred-update-metrics"),
                         8192, 9, np.random.default_rng(8264901))
data["opp_cls"] = np.where(data["aux_opp_target"].sum(-1) > 0, data["aux_opp_target"].argmax(-1), -1)
opt = torch.optim.AdamW(net.param_groups(args.weight_decay), lr=args.lr, eps=1e-5, fused=True)

def update():
    return ppo_update(net, opt, data, args, device, False, False)

torch.manual_seed(8264901)
update()
torch.cuda.synchronize()
assert net._damage_compiled is not None
start = time.perf_counter()
update()
torch.cuda.synchronize()
normal_s = time.perf_counter() - start
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as run:
    start = time.perf_counter()
    metrics = update()
    torch.cuda.synchronize()
    profiled_s = time.perf_counter() - start

events = [{
    "key": item.key, "count": item.count, "self_cpu_us": item.self_cpu_time_total,
    "self_device_us": item.self_device_time_total, "total_device_us": item.device_time_total,
} for item in run.key_averages()]
sync = [entry for entry in events if "synchronize" in entry["key"].lower() or "scalar_dense" in entry["key"].lower()]
print(json.dumps({
    "device": torch.cuda.get_device_name(), "torch": torch.__version__, "compiled_damage": True,
    "transitions": 8192, "epochs": 1, "batch": 4096, "micro_batch": 2048, "unprofiled_s": normal_s,
    "profiled_s": profiled_s, "logged_damage_s": metrics["perf/damage_s"],
    "top_self_device": sorted(events, key=lambda item: item["self_device_us"], reverse=True)[:20],
    "top_self_cpu": sorted(events, key=lambda item: item["self_cpu_us"], reverse=True)[:20],
    "sync_events": sync,
}, indent=2))
