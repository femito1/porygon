"""K2 Stage 0: virtual PPO batch sizes at frozen cd@2030 weights.

No optimizer step. Reads the pre-registered procedure in K2-STAGE0-PREREG.md.
An official run writes metrics.json and VERDICT.txt. A smoke run does not.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import queue
import threading
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from decide import BATCHES, PROJ_DIM, ROLLOUT_N, SEED, cosine, verdict
from project import SRHT

from porygon.fastenv_v2 import FastCollector, build_env
from porygon.v2.model import batch_to_tensors, model_keys, net_from_checkpoint
from porygon.v2.train import aux_losses, build_rollout, ppo_losses, rollout_damage
from porygon.v2.workers import Packer, gen_of


def recipe_error(args, beta: float) -> str | None:
    checks = [
        (args.collector == "fastenv", f"collector {args.collector}"),
        (bool(args.no_overlap), "overlap is enabled"),
        (bool(args.no_bf16), "bf16 is enabled"),
        (not getattr(args, "decoupled", False), "decoupled PPO"),
        (not getattr(args, "distill", None), "distill"),
        (args.batch_size == 4096, f"batch_size {args.batch_size}"),
        (args.micro_batch == 2048, f"micro_batch {args.micro_batch}"),
        (args.rollout == 40960, f"rollout {args.rollout}"),
        (args.n_epochs == 3, f"n_epochs {args.n_epochs}"),
        (abs(args.lr - 7e-5) < 1e-12, f"lr {args.lr}"),
        (abs(args.max_grad_norm - 0.5) < 1e-9, f"max_grad_norm {args.max_grad_norm}"),
        (abs(args.clip_range - 0.1) < 1e-9, f"clip_range {args.clip_range}"),
        (beta == 0.0, f"kl-anchor beta {beta}"),
    ]
    bad = [msg for ok, msg in checks if not ok]
    return ", ".join(bad) if bad else None


def write_result(out: Path, body: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(body, indent=1)
    tmp = out / "metrics.json.tmp"
    tmp.write_text(text)
    os.replace(tmp, out / "metrics.json")
    lines = [f"DECISION: {body['decision']}", *body.get("reasons", [])]
    vtmp = out / "VERDICT.txt.tmp"
    vtmp.write_text("\n".join(lines) + "\n")
    os.replace(vtmp, out / "VERDICT.txt")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--rollouts", type=int, required=True)
    ap.add_argument("--rollout", type=int, required=True)
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--official", action="store_true")
    ap.add_argument("--device", default="cuda")
    p = ap.parse_args()
    t0 = time.time()
    torch.manual_seed(p.seed)
    np.random.seed(p.seed)
    torch.set_float32_matmul_precision("high")
    dev = torch.device(p.device)
    if p.official and dev.type == "cuda":
        name = torch.cuda.get_device_name(dev)
        if "A30" in name:
            write_result(p.out, {"decision": "FAILED", "reasons": [f"refusing to run on {name}"]})
            return 0

    rk = torch.load(p.ckpt, map_location="cpu", weights_only=False)
    args = Namespace(**dict(rk["args"]))
    steps_ck = int(rk.get("counters", {}).get("steps", -1))
    beta = (args.kl_anchor_coef * max(0.0, 1.0 - steps_ck / max(1, args.kl_anchor_decay_steps))
            if args.kl_anchor else 0.0)
    err = recipe_error(args, beta)
    if err:
        msg = f"checkpoint recipe does not match the pre-registration: {err}"
        if p.official:
            write_result(p.out, {"decision": "FAILED", "reasons": [msg]})
            return 0
        print(msg, flush=True)
        return 1
    if p.official and (p.rollouts != 8 or p.rollout != ROLLOUT_N or p.epochs != 3 or p.seed != SEED):
        write_result(p.out, {"decision": "FAILED", "reasons": [
            f"official run must be 8 x {ROLLOUT_N}, 3 epochs, seed {SEED}"]})
        return 0

    ck = torch.load(p.ckpt, map_location="cpu", weights_only=False)
    net = net_from_checkpoint(ck).to(dev).train()
    if net.gen != 9 or net.gen != gen_of(args.format):
        msg = f"gen {net.gen} format {args.format}"
        if p.official:
            write_result(p.out, {"decision": "FAILED", "reasons": [msg]})
            return 0
        print(msg, flush=True)
        return 1
    damage_params = sum(q.numel() for n, q in net.named_parameters() if n.startswith("damage."))
    if damage_params:
        msg = "trainable damage parameters"
        if p.official:
            write_result(p.out, {"decision": "FAILED", "reasons": [msg]})
            return 0
        print(msg, flush=True)
        return 1
    actor = copy.deepcopy(net).eval()
    params = [q for _, q in net.named_parameters()]
    n_params = sum(q.numel() for q in params)
    projector = SRHT(n_params, PROJ_DIM, p.seed)

    @torch.no_grad()
    def act(batch: dict):
        t = batch_to_tensors(batch, dev, keys=model_keys(net.gen) + ["drop_seed"])
        out = actor(t, aux=False)
        logp_all = torch.log_softmax(out["logits"].float(), -1)
        a = torch.multinomial(logp_all.exp(), 1).squeeze(1)
        return (a.cpu().numpy(), logp_all.gather(1, a[:, None]).squeeze(1).cpu().numpy(),
                out["value"].float().cpu().numpy(), logp_all.exp().cpu().numpy())

    args.pool_battles, args.fastenv_pool_share, args.p_frozen, args.p_baseline = 0, 0.0, 0.0, 0.0
    args.fastenv_workers = p.workers
    workers = build_env(args, p.seed)
    packer = Packer(net.gen)
    col = FastCollector(workers.env, packer, act, None, id_dropout=net.cfg["id_dropout"] > 0, seed=p.seed,
                        pool_per_worker=0, pool_dir=None, p_baseline=0.0, p_frozen=0.0, on_policy=True)
    req, outq, stop = threading.Semaphore(0), queue.Queue(), threading.Event()
    th = threading.Thread(target=col.run, args=(p.rollout, req, outq, stop), daemon=True)
    th.start()
    keys = model_keys(net.gen) + ["drop_seed"]

    def fail_official(msg: str) -> int:
        if p.official:
            write_result(p.out, {"decision": "FAILED", "reasons": [msg], "wall_s": round(time.time() - t0, 1)})
            return 0
        print(msg, flush=True)
        return 1

    def accumulate(idx: torch.Tensor, tensors: dict, dmg_all) -> tuple[np.ndarray, float]:
        adv_all = tensors["adv"][idx]
        adv_all = (adv_all - adv_all.mean()) / (adv_all.std() + 1e-8)
        mbs = args.micro_batch if args.micro_batch < len(idx) else len(idx)
        pol_acc = [torch.zeros(q.shape, device=q.device, dtype=torch.float32) for q in params]
        tot_acc = [torch.zeros(q.shape, device=q.device, dtype=torch.float32) for q in params]
        for c0 in range(0, len(idx), mbs):
            sub = idx[c0:c0 + mbs]
            w = len(sub) / len(idx)
            mb = {k: v[sub] for k, v in tensors.items()}
            obs = {k: (mb[k].long() if not mb[k].is_floating_point() and mb[k].dtype != torch.bool else mb[k])
                   for k in keys}
            dmg = None if dmg_all is None else {k: v[sub] for k, v in dmg_all.items()}
            mb["adv"] = adv_all[c0:c0 + mbs]
            out = net(obs, dmg=dmg)
            losses = ppo_losses(out, mb, args, normalized=True)
            aux = aux_losses(out, mb, None)
            pol = losses["pg"] - args.ent_coef * losses["ent"] + args.zero_avoid_coef * losses["za"]
            tot = pol + args.vf_coef * losses["vf"] + args.aux_coef * aux
            g_pol = torch.autograd.grad(w * pol, params, retain_graph=True, allow_unused=True)
            g_tot = torch.autograd.grad(w * tot, params, allow_unused=True)
            for acc, gs in ((pol_acc, g_pol), (tot_acc, g_tot)):
                for a, g in zip(acc, gs):
                    if g is not None:
                        a.add_(g.float())
            del out, losses, aux, pol, tot, g_pol, g_tot
        flat = torch.cat([g.flatten() for g in pol_acc]).detach().cpu().numpy().astype(np.float64, copy=False)
        tot_norm = float(torch.sqrt(sum((g.float() * g.float()).sum() for g in tot_acc)).item())
        del pol_acc, tot_acc
        return flat, tot_norm

    refs: list[np.ndarray] = []
    rolls: list[dict] = []
    ep0_32768: list[np.ndarray | None] = []
    info = []
    try:
        for r in range(p.rollouts):
            req.release()
            item = outq.get(timeout=6 * 3600)
            if isinstance(item, BaseException):
                raise item
            segs, eps, collect_s = item
            data = build_rollout(segs, packer, args.gamma, args.gae_lambda)
            n = len(data["action"])
            print(f"rollout {r}: collected {n} in {collect_s:.0f}s", flush=True)
            if n < p.rollout:
                return fail_official(f"rollout {r} has {n} transitions, need at least {p.rollout}")
            if n > p.rollout:
                data = {k: v[:p.rollout] for k, v in data.items()}
                n = p.rollout
            info.append({"transitions": n, "games": len(eps), "collect_s": round(collect_s, 1)})
            tensors = {k: torch.from_numpy(np.ascontiguousarray(v)).to(dev) for k, v in data.items()}
            with torch.no_grad():
                dmg_all = rollout_damage(net, tensors, keys)
            flat, _tn = accumulate(torch.arange(n, device=dev), tensors, dmg_all)
            refs.append(projector.apply(flat))
            del flat
            cells = {str(b): {"proj": [], "tot_norm": [], "pair_cos": []} for b in BATCHES}
            saved_ep0 = None
            for epoch in range(p.epochs):
                rng = np.random.Generator(np.random.PCG64(p.seed + 10007 * r + epoch))
                perm = rng.permutation(n)
                for b in BATCHES:
                    nb = n // b
                    vecs = []
                    for j in range(nb):
                        sl = perm[j * b:(j + 1) * b]
                        flat, tn = accumulate(torch.as_tensor(sl, device=dev), tensors, dmg_all)
                        vecs.append(projector.apply(flat))
                        cells[str(b)]["tot_norm"].append(tn)
                        del flat
                    for j in range(0, len(vecs) - 1, 2):
                        cells[str(b)]["pair_cos"].append(cosine(vecs[j], vecs[j + 1]))
                    if b == 32768 and epoch == 0 and vecs:
                        saved_ep0 = vecs[0]
                    cells[str(b)]["proj"].extend(vecs)
                print(f"rollout {r} epoch {epoch} done", flush=True)
            rolls.append(cells)
            ep0_32768.append(saved_ep0)
            del tensors, dmg_all, data, segs
            if dev.type == "cuda":
                torch.cuda.empty_cache()
    finally:
        stop.set()
        try:
            workers.close()
        except Exception as e:  # noqa: BLE001
            print(f"workers.close: {e!r}", flush=True)

    if not p.official:
        smoke = {"rollouts": info, "ref_dim": int(refs[0].shape[0]) if refs else 0,
                 "n_params": n_params, "wall_s": round(time.time() - t0, 1)}
        p.out.mkdir(parents=True, exist_ok=True)
        (p.out / "smoke.json").write_text(json.dumps(smoke, indent=1))
        print(f"smoke done {smoke}", flush=True)
        return 0

    if len(refs) != 8:
        return fail_official(f"{len(refs)} reference gradients")
    total = np.stack(refs).sum(axis=0)
    payload_rolls = []
    ref_norms = []
    for i, cells in enumerate(rolls):
        ref = (total - refs[i]) / (len(refs) - 1)
        ref_norms.append(float(np.linalg.norm(ref)))
        ro = {}
        for b in BATCHES:
            cell = cells[str(b)]
            denom = float(np.dot(ref, ref))
            mse = []
            for g in cell["proj"]:
                diff = g - ref
                mse.append(float(np.dot(diff, diff) / denom) if denom > 0.0 else float("nan"))
            ro[str(b)] = {"mse": mse, "tot_norm": cell["tot_norm"], "pair_cos": cell["pair_cos"]}
        payload_rolls.append(ro)
    cross = []
    held = [v for v in ep0_32768 if v is not None]
    for i in range(len(held)):
        for j in range(i + 1, len(held)):
            cross.append(cosine(held[i], held[j]))
    payload = {"rollouts": payload_rolls, "ref_norms": ref_norms, "cross_pair_cos_32768": cross,
               "collect": info, "n_params": n_params, "proj_dim": PROJ_DIM, "seed": p.seed,
               "wall_s": round(time.time() - t0, 1)}
    decided = verdict(payload)
    body = {"decision": decided["decision"], "reasons": decided["reasons"], "summary": decided["summary"], **payload}
    write_result(p.out, body)
    print(f"DECISION: {decided['decision']}", flush=True)
    for line in decided["reasons"]:
        print(line, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
