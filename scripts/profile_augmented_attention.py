"""Test Flash Attention with learned matchup biases represented as dot products."""

import argparse
from contextlib import nullcontext
import json
from statistics import median
import time
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from porygon.v2.model import batch_to_tensors, load, model_keys
from porygon.v2.spec import N_MONS
from porygon.v2.train import parse_args, ppo_update
from scripts.profile_v2_update import synthetic_rollout


SDPA = F.scaled_dot_product_attention


def augmented_attention(q, k, v, attn_mask, *, flash):
    # Model layout is field, 12 Pokémon, then action tokens. The field query has
    # no matchup term and reveals the key mask common to all query rows.
    t, d = q.shape[-2:]
    scale = d**-0.5
    mon_keys = attn_mask[..., 1:1 + N_MONS]
    matchup = torch.where(torch.isfinite(mon_keys), mon_keys, 0) / scale
    blocked = ~torch.isfinite(attn_mask[..., 0, :])
    basis = F.pad(torch.eye(N_MONS, dtype=q.dtype, device=q.device), (0, 0, 1, t - N_MONS - 1))
    basis = basis.expand(*q.shape[:-2], -1, -1)
    key_penalty = blocked.to(q.dtype).unsqueeze(-1) * -4096
    pad = -(d + N_MONS + 1) % 8
    qp = F.pad(torch.cat((q, matchup, torch.ones_like(q[..., :1])), dim=-1), (0, pad))
    kp = F.pad(torch.cat((k, basis, key_penalty), dim=-1), (0, pad))
    vp = F.pad(v, (0, N_MONS + 1 + pad))
    if flash:
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            out = SDPA(qp.bfloat16(), kp.bfloat16(), vp.bfloat16(), scale=scale).to(q.dtype)
    else:
        out = SDPA(qp, kp, vp, scale=scale)
    return out[..., :d]


def exact_check():
    torch.manual_seed(4)
    shape = (3, 2, 21, 32)
    q, k, v = [torch.randn(shape, dtype=torch.float64, requires_grad=True) for _ in range(3)]
    pair = torch.randn((*shape[:2], N_MONS, N_MONS), dtype=torch.float64, requires_grad=True)
    key_mask = torch.zeros(shape[0], 1, 1, shape[-2], dtype=torch.float64)
    key_mask[1, 0, 0, 9:13] = -torch.inf
    mask = F.pad(pair, (1, 8, 1, 8)) + key_mask
    direct = SDPA(q, k, v, attn_mask=mask)
    lifted = augmented_attention(q, k, v, mask, flash=False)
    deriv_direct = torch.autograd.grad(direct.square().sum(), (q, k, v, pair), retain_graph=True)
    deriv_lifted = torch.autograd.grad(lifted.square().sum(), (q, k, v, pair))
    outputs = (direct, *deriv_direct)
    comparison = (lifted, *deriv_lifted)
    error = [float((a - b).detach().abs().max()) for a, b in zip(outputs, comparison, strict=True)]
    assert max(error) <= 1e-12
    return error


def mode(name):
    if name == "fp32":
        return nullcontext()

    def attention(q, k, v, attn_mask=None):
        if attn_mask is None:
            return SDPA(q, k, v)
        if name == "bf16_bias":
            return SDPA(q.bfloat16(), k.bfloat16(), v.bfloat16(), attn_mask=attn_mask.bfloat16()).to(q.dtype)
        return augmented_attention(q, k, v, attn_mask, flash=True)

    return patch.object(F, "scaled_dot_product_attention", attention)


def compare(args, exact):
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    net = load(args.checkpoint, device)
    assert net.gen == 9 and net.damage is not None
    net.compile_damage()
    initial = {name: value.detach().cpu().clone() for name, value in net.state_dict().items()}
    rng = np.random.default_rng(8264917)
    data = synthetic_rollout(args.fixture, args.transitions, 9, rng)
    data["opp_cls"] = np.where(data["aux_opp_target"].sum(-1) > 0, data["aux_opp_target"].argmax(-1), -1)
    training = parse_args(["--format", "gen9randombattle", "--batch-size", "4096",
                           "--micro-batch", "2048", "--n-epochs", str(args.epochs), "--lr", "7e-5"])
    keys = model_keys(9)
    obs = batch_to_tensors({key: data[key][:512] for key in keys}, device)
    mask = obs["action_mask"] > 0
    methods = ("fp32", "bf16_bias") if args.skip_flash else ("fp32", "bf16_bias", "augmented_flash")

    def predict(name):
        net.eval()
        with mode(name), torch.inference_mode():
            return torch.log_softmax(net(obs, aux=False)["logits"].float(), -1)

    predictions = {name: predict(name) for name in methods}
    times = {name: [] for name in methods}

    def run(name, seed):
        net.load_state_dict(initial)
        opt = torch.optim.AdamW(net.param_groups(training.weight_decay), lr=training.lr, eps=1e-5, fused=True)
        torch.manual_seed(seed)
        torch.cuda.synchronize()
        started = time.perf_counter()
        with mode(name):
            metrics = ppo_update(net, opt, data, training, device, False, False)
        torch.cuda.synchronize()
        assert np.isfinite(metrics["loss/total"])
        return time.perf_counter() - started

    after_update = {}
    for name in methods:
        run(name, 8264917)
        after_update[name] = predict("fp32")
    for i in range(args.pairs):
        rotation = i % len(methods)
        for name in methods[rotation:] + methods[:rotation]:
            times[name].append(run(name, 8264918 + i))

    def kl(ref, lp):
        return float((ref.exp() * torch.where(mask, ref - lp, 0)).sum(-1).mean().item())

    ref = predictions["fp32"]
    probes = {}
    for name in methods[1:]:
        lp = predictions[name]
        probes[name] = {"kl_fp32_to_candidate": kl(ref, lp),
                        "post_update_kl_using_fp32_inference": kl(after_update["fp32"], after_update[name]),
                        "greedy_disagreement": float((lp.argmax(-1) != ref.argmax(-1)).float().mean().item()),
                        "median_paired_speed_ratio": median(a / b for a, b in
                                                             zip(times["fp32"], times[name], strict=True))}
    return {"fp64_output_and_gradient_errors": exact, "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__, "seconds": times, "comparisons": probes,
            "transitions": args.transitions, "epochs": args.epochs, "pairs": args.pairs,
            "compiled_damage": getattr(net, "_damage_compiled", None) is not None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture")
    parser.add_argument("checkpoint")
    parser.add_argument("--transitions", type=int, default=8192)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--skip-flash", action="store_true")
    args = parser.parse_args()
    if args.transitions < 512 or min(args.epochs, args.pairs) < 1:
        parser.error("require at least 512 samples and positive epochs and timing pairs")
    result = compare(args, exact_check())
    print(json.dumps(result, indent=2, allow_nan=False))
