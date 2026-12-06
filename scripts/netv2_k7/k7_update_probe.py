"""Actual production PPO-update mechanics probe; never a strength experiment.

Run in an allocated GPU job, with PYTHONPATH=src and the pinned Showdown pack.
Independent collectors supply train and holdout games; each arm starts afresh.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
import math
import os
import queue
import random
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


def batches(n: int, batch: int) -> list[int]:
    """Production includes the short tail, unless it contains fewer than 2 rows."""
    return [min(batch, n - i) for i in range(0, n, batch) if min(batch, n - i) >= 2]


def finite_tree(obj) -> bool:
    if isinstance(obj, dict):
        return all(finite_tree(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(finite_tree(v) for v in obj)
    return not isinstance(obj, (float, np.floating)) or math.isfinite(obj)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def validate_recipe(recipe, checkpoint):
    locked = dict(collector="fastenv", no_overlap=True, no_bf16=True, decoupled=False,
                  micro_batch=2048, batch_size=4096, rollout=40960, n_epochs=3,
                  lr=7e-5, max_grad_norm=.5, clip_range=.1, weight_decay=.01)
    for name, expected in locked.items():
        if not hasattr(recipe, name) or getattr(recipe, name) != expected:
            raise ValueError(f"recipe {name} must equal {expected!r}")
    if getattr(recipe, "distill", None):
        raise ValueError("distillation recipe is unsupported")
    if getattr(recipe, "kl_anchor", None):
        step = checkpoint.get("counters", {}).get("steps", -1)
        beta = getattr(recipe, "kl_anchor_coef", 0) * max(0., 1 - step / max(1, recipe.kl_anchor_decay_steps))
        if beta != 0:
            raise ValueError("active KL anchor recipe is unsupported")
    cooldown = getattr(recipe, "cooldown_start", None)
    if cooldown is not None:
        raise ValueError("require a continuing parent without a cooldown schedule")
    if "optimizer" not in checkpoint:
        raise ValueError("require saved Adam state from the continuing parent")


def validate_adam(opt, expected_decays):
    if len(opt.param_groups) != len(expected_decays):
        raise ValueError("Adam parameter-group count mismatch")
    for group, decay in zip(opt.param_groups, expected_decays):
        if tuple(group["betas"]) != (.9, .999) or group["eps"] != 1e-5 or group["weight_decay"] != decay:
            raise ValueError("restored Adam hyperparameters differ from locked recipe")
        for parameter in group["params"]:
            state = opt.state.get(parameter, {})
            for name in ("exp_avg", "exp_avg_sq"):
                if name not in state or state[name].shape != parameter.shape:
                    raise ValueError(f"missing or mismatched Adam {name}")
            if any(torch.is_tensor(value) and not torch.isfinite(value).all() for value in state.values()):
                raise ValueError("nonfinite Adam state")


def collect(actor, recipe, count: int, seed: int, workers: int, deadline: float):
    # Same collection path as K2, but new env/process seeds for every dataset.
    from porygon.fastenv_v2 import FastCollector, build_env
    from porygon.v2.model import batch_to_tensors, model_keys
    from porygon.v2.train import build_rollout
    from porygon.v2.workers import Packer

    cfg = copy.deepcopy(recipe)
    cfg.pool_battles = cfg.fastenv_pool_share = cfg.p_frozen = cfg.p_baseline = 0
    cfg.fastenv_workers = workers
    seed_all(seed)
    dev = next(actor.parameters()).device

    @torch.no_grad()
    def act(obs):
        t = batch_to_tensors(obs, dev, keys=model_keys(actor.gen) + ["drop_seed"])
        out = actor(t, aux=False)
        lp = torch.log_softmax(out["logits"].float(), -1)
        action = torch.multinomial(lp.exp(), 1).squeeze(1)
        return (action.cpu().numpy(), lp.gather(1, action[:, None]).squeeze(1).cpu().numpy(),
                out["value"].cpu().numpy(), lp.exp().cpu().numpy())

    env = build_env(cfg, seed)
    packer = Packer(actor.gen)
    collector = FastCollector(env.env, packer, act, None,
                              id_dropout=actor.cfg["id_dropout"] > 0, seed=seed,
                              pool_per_worker=0, pool_dir=None, p_baseline=0,
                              p_frozen=0, on_policy=True)
    request, output, stop = threading.Semaphore(0), queue.Queue(), threading.Event()
    worker = threading.Thread(target=collector.run, args=(count, request, output, stop), daemon=True)
    worker.start()
    try:
        request.release()
        item = output.get(timeout=max(0.01, deadline - time.monotonic()))
        if isinstance(item, BaseException):
            raise item
        segments, episodes, seconds = item
        data = build_rollout(segments, packer, cfg.gamma, cfg.gae_lambda)
        if len(data["action"]) < count:
            raise RuntimeError("collector returned too few rows")
        from porygon.v2.model import COL
        tera_valid = data["aux_tera"][:count] >= 0
        tera_hidden = data["mon_num"][:count, 6:, COL["terastallized"]] == 0
        return {k: v[:count] for k, v in data.items()}, {
            "seed": seed, "kept_rows": count, "collected_rows": len(data["action"]),
            "finished_games": len(episodes), "collect_s": seconds,
            "aux_tera_valid": int(tera_valid.sum()),
            "aux_tera_valid_hidden": int((tera_valid & tera_hidden).sum()),
            "selection": "whole-collection GAE then deterministic prefix; independent environment seeds",
        }
    finally:
        stop.set()
        env.close()
        worker.join(timeout=5)


@torch.no_grad()
def evaluate(net, parent, data, device, chunk=2048):
    """Exact categorical KL and fixed-advantage surrogate on unseen games.

    Drop seeds are held fixed. This is a local movement diagnostic, not an
    unbiased estimate of candidate return (the state distribution is parent).
    """
    from porygon.v2.model import batch_to_tensors, model_keys
    n = len(data["action"])
    advantages = data["adv"].astype(np.float64)
    advantages = (advantages - advantages.mean()) / (advantages.std(ddof=1) + 1e-8)
    totals = dict(kl_parent_candidate=0., surrogate_gain=0., value_mse=0., entropy=0.)
    keys = model_keys(net.gen) + ["drop_seed"]
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        obs = batch_to_tensors({k: v[start:end] for k, v in data.items()}, device, keys=keys)
        before, after = parent(obs, aux=False), net(obs, aux=False)
        lp0 = torch.log_softmax(before["logits"].float(), -1)
        lp1 = torch.log_softmax(after["logits"].float(), -1)
        legal = obs["action_mask"] > 0
        prob0 = torch.where(legal, lp0.exp(), 0.)
        prob1 = torch.where(legal, lp1.exp(), 0.)
        kl = (prob0 * torch.where(legal, lp0 - lp1, 0.)).sum(-1)
        actions = torch.as_tensor(data["action"][start:end], device=device).long()[:, None]
        ratio = (lp1.gather(1, actions) - lp0.gather(1, actions)).squeeze(1).exp()
        adv = torch.as_tensor(advantages[start:end], device=device)
        ret = torch.as_tensor(data["ret"][start:end], device=device)
        entropy = -(prob1 * torch.where(legal, lp1, 0.)).sum(-1)
        for k, val in (("kl_parent_candidate", kl), ("surrogate_gain", (ratio - 1) * adv),
                       ("value_mse", (after["value"] - ret).square()), ("entropy", entropy)):
            totals[k] += float(val.sum().cpu()) / n
    return totals


def atomic_json(path: Path, body):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(body, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def main():
    from porygon.v2.model import net_from_checkpoint
    from porygon.v2.train import ppo_update

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--sha256", required=True, help="Immutable checkpoint digest, required even for smoke")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=82612061)
    ap.add_argument("--replicates", type=int, default=4)
    ap.add_argument("--rollout", type=int, default=40960)
    ap.add_argument("--rollout-blocks", type=int, choices=(1, 4), default=1)
    ap.add_argument("--heldout", type=int, default=40960)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--arms", type=int, nargs="+", default=[4096, 8192, 32768])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-seconds", type=float, default=6900.)
    ap.add_argument("--fresh-adam", action="store_true", help="All arms reset Adam; never silently fallback")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "STATUS").write_text("RUNNING\n")
    started = time.monotonic()
    deadline = started + args.max_seconds
    body = {"decision": "FAILED", "config": vars(args).copy(), "replicates": []}
    body["config"]["ckpt"], body["config"]["out"] = str(args.ckpt), str(args.out)
    try:
        digest = hashlib.sha256(args.ckpt.read_bytes()).hexdigest()
        if digest != args.sha256:
            raise RuntimeError("checkpoint sha256 mismatch")
        if min(args.replicates, args.epochs, args.workers) < 1 or min(args.rollout, args.heldout, *args.arms) < 2:
            raise ValueError("counts must be positive and datasets at least two rows")
        device = torch.device(args.device)
        if device.type == "cuda":
            name = torch.cuda.get_device_name(device)
            if "A16" not in name:
                raise RuntimeError(f"official and GPU smoke require A16, got {name}")
            body["gpu"] = name
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        if args.fresh_adam:
            raise RuntimeError("fresh Adam is not part of this registered continuing-parent experiment")
        recipe = SimpleNamespace(**ck["args"])
        validate_recipe(recipe, ck)
        recipe.lr, recipe.n_epochs = 7e-5, args.epochs
        body["recipe_overrides"] = {"lr_after_loading_adam": recipe.lr, "epochs": args.epochs,
            "collection": "selfplay-only, differs from mixed production league", "damage_compilation": "eager"}
        body["source_sha256"] = {}
        for module in ("porygon.v2.train", "porygon.v2.model", "porygon.v2.workers", "porygon.v2.spec", "porygon.fastenv_v2"):
            file = Path(importlib.import_module(module).__file__).resolve()
            body["source_sha256"][module] = hashlib.sha256(file.read_bytes()).hexdigest()
        body["showdown_path"] = os.environ.get("PORYGON_PS")
        parent = net_from_checkpoint(ck).to(device).eval()
        initial_groups = parent.param_groups(recipe.weight_decay)
        initial_opt = torch.optim.AdamW(initial_groups, lr=recipe.lr, betas=(.9, .999), eps=1e-5,
                                        fused=device.type == "cuda")
        initial_opt.load_state_dict(copy.deepcopy(ck["optimizer"]))
        validate_adam(initial_opt, [recipe.weight_decay, 0.])
        del initial_opt
        if device.type == "cuda":
            torch.set_float32_matmul_precision("high")
        body["adam_initialization"] = "fresh" if args.fresh_adam else "checkpoint state identically restored per arm"
        for replicate in range(args.replicates):
            base_seed = args.seed + 1000 * replicate
            pieces, collection = [], []
            for block in range(args.rollout_blocks):
                data, info = collect(parent, recipe, args.rollout, base_seed + block, args.workers, deadline)
                pieces.append(data)
                collection.append(info)
            train = {k: np.concatenate([x[k] for x in pieces]) for k in pieces[0]}
            del pieces
            heldout, held_info = collect(parent, recipe, args.heldout, base_seed + 500, args.workers, deadline)
            record = {"replicate": replicate, "train_collection": collection, "heldout_collection": held_info, "arms": {}}
            body["replicates"].append(record)
            # Rotate order to keep compile/cache/wall-time biases from always helping one arm.
            order = args.arms[replicate % len(args.arms):] + args.arms[:replicate % len(args.arms)]
            for batch in order:
                if time.monotonic() >= deadline:
                    raise TimeoutError("probe wall budget exceeded")
                seed_all(base_seed + 900)
                net = net_from_checkpoint(ck).to(device).train()
                groups = net.param_groups(recipe.weight_decay)
                expected_decays = [group["weight_decay"] for group in groups]
                opt = torch.optim.AdamW(groups, lr=recipe.lr,
                                        betas=(.9, .999), eps=1e-5, fused=device.type == "cuda")
                if not args.fresh_adam:
                    opt.load_state_dict(copy.deepcopy(ck["optimizer"]))
                validate_adam(opt, expected_decays)
                for group in opt.param_groups:
                    group["lr"] = recipe.lr
                cfg = copy.deepcopy(recipe)
                cfg.batch_size = batch
                sizes = batches(len(train["action"]), batch)
                epoch_metrics, hook_seconds, steps = [], [0.], [0]
                def after_step(_opt, _args, _kwargs):
                    steps[0] += 1
                    if steps[0] % len(sizes) == 0:
                        ts = time.monotonic()
                        sample = {k: v[:min(4096, len(heldout["action"]))] for k, v in heldout.items()}
                        epoch_metrics.append(evaluate(net, parent, sample, device))
                        hook_seconds[0] += time.monotonic() - ts
                    if time.monotonic() >= deadline:
                        raise TimeoutError("probe wall budget exceeded during update")
                handle = opt.register_step_post_hook(after_step)
                begin = time.monotonic()
                try:
                    metrics = ppo_update(net, opt, train, cfg, device, amp=False, measure_ratio=False)
                finally:
                    handle.remove()
                elapsed = time.monotonic() - begin
                if steps[0] != args.epochs * len(sizes):
                    raise RuntimeError("production optimizer step count differs from planned tail handling")
                result = {"batch": batch, "micro_batch": cfg.micro_batch,
                          "train_rows": len(train["action"]), "sample_presentations": len(train["action"]) * args.epochs,
                          "minibatch_sizes_per_epoch": sizes, "adam_steps": steps[0],
                          "update_wall_s": elapsed, "epoch_monitor_s": hook_seconds[0],
                          "update_s_excluding_monitor": elapsed - hook_seconds[0],
                          "training_metrics": metrics, "epoch_heldout": epoch_metrics,
                          "heldout": evaluate(net, parent, heldout, device)}
                if not finite_tree(result) or any(not torch.isfinite(p).all() for p in net.parameters()):
                    raise RuntimeError("non-finite metric or parameter")
                record["arms"][str(batch)] = result
                atomic_json(args.out / "metrics.partial.json", body)
                del net, opt
            del train, heldout
        body["decision"] = "MECHANICS-PASS"
        body["interpretation"] = "Finite actual updates completed; no strength or sample-efficiency claim. No training fork is automatically authorised."
    except Exception as error:
        body["error"] = f"{type(error).__name__}: {error}"
        (args.out / "FAILED").write_text(body["error"] + "\n")
    body["wall_s"] = time.monotonic() - started
    atomic_json(args.out / "metrics.json", body)
    (args.out / "VERDICT.txt").write_text(f"DECISION: {body['decision']}\nNo strength claim; no training fork automatically authorised.\n")
    (args.out / "STATUS").write_text(body["decision"] + "\n")
    return 0 if body["decision"] == "MECHANICS-PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
