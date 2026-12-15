"""Fit a leaf critic to the final scores of games, and judge it on games it never touched (VALUEFIT2-PREREG.md).

Games are split by team pair: 70% train, 10% select, 20% gate. Two recipes are tried: the value head on the frozen trunk, and a full copy of the
network used as a separate critic. The trained checkpoint with the lowest log loss on the select pairs is kept; the untouched network is not a
candidate, so a critic always differs from it. The gate pairs then compare it with the original critic and with the original critic after a
two-parameter recalibration fitted on the train pairs (a critic that only rescales probabilities does not choose better moves).

    python critic_fit.py fit --net NET --dumps D*.npz --out OUT.pt --report OUT.json
    python critic_fit.py score --net NET --critics A.pt B.pt --dumps D*.npz --report OUT.json   (gate pairs of other games)
"""
from __future__ import annotations

import argparse
import copy
import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from porygon.v2.model import batch_to_tensors, load, save

HEAD_LR = (1e-6, 3e-6, 1e-5, 3e-5, 1e-4)
FULL_LR = (1e-6, 3e-6, 1e-5)
HEAD_EPOCHS, FULL_EPOCHS, CHECKS = 10, 3, 4  # CHECKS select evaluations per epoch
SPLIT_SEED = 20261215
MIN_GAIN, MIN_DP = 0.001, 0.01  # the gate's least log-loss gain and least mean change of the win probability
bce = F.binary_cross_entropy_with_logits


def read(paths):
    parts = []
    for p in sorted(paths, key=lambda p: int(re.search(r"(\d+)\.npz$", p.name)[1])):
        d = dict(np.load(p))
        d["gpair"] = d["pair"].astype(np.int64) + 100000 * int(re.search(r"(\d+)\.npz$", p.name)[1])
        parts.append(d)
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    keep = ~np.isnan(data["z"])
    return {k: v[keep] for k, v in data.items()}, int((~keep).sum())


def split(data):
    """Row indices of the train, select and gate pairs: a function of the pair id only, so the two game sets share it."""
    u = {int(p): np.random.default_rng([SPLIT_SEED, int(p)]).random() for p in np.unique(data["gpair"])}
    r = np.array([u[int(p)] for p in data["gpair"]])
    return np.flatnonzero(r < .7), np.flatnonzero((r >= .7) & (r < .8)), np.flatnonzero(r >= .8)


def obs(data, idx, device):
    return batch_to_tensors({k[4:]: data[k][idx] for k in data if k.startswith("obs_")}, device)


@torch.no_grad()
def logits(net, data, idx, device, size=1024):
    net.eval()
    return torch.cat([net(obs(data, idx[s:s + size], device), aux=False)["win_logit"].float().cpu() for s in range(0, len(idx), size)])


@torch.no_grad()
def features(net, data, idx, device, size=1024):
    net.eval()
    got = []
    hook = net.value_head.register_forward_pre_hook(lambda _m, inp: got.append(inp[0].detach().float()))
    for s in range(0, len(idx), size):
        net(obs(data, idx[s:s + size], device), aux=False)
    hook.remove()
    return torch.cat(got)


def targets(data, idx):
    return torch.from_numpy(data["z"][idx].astype(np.float32))


def platt(x, z):
    """Scale and shift of a logit, by maximum likelihood."""
    ab = torch.tensor([1.0, 0.0], requires_grad=True)
    opt = torch.optim.LBFGS([ab], max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = bce(ab[0] * x + ab[1], z)
        loss.backward()
        return loss
    opt.step(closure)
    return [float(v) for v in ab.detach()]


def gain(old, new, z, pair, reps=2000):
    """Log loss of `old` minus that of `new` (positive: new is better), 95% interval from resampling team pairs."""
    d = (bce(old, z, reduction="none") - bce(new, z, reduction="none")).double().numpy()
    _, inv = np.unique(pair, return_inverse=True)
    total, count = np.bincount(inv, d), np.bincount(inv)
    g = np.random.default_rng(0)
    boot = []
    for _ in range(reps):
        j = g.integers(0, len(total), len(total))
        boot.append(total[j].sum() / count[j].sum())
    return {"gain": float(d.mean()), "ci95": [float(q) for q in np.percentile(boot, [2.5, 97.5])], "pairs": int(len(total)), "rows": int(len(d))}


def fit_head(net, x, z, tr, xs, zs, lr, seed, device):
    """(select loss, state) of the best checkpoint of one head run."""
    head = copy.deepcopy(net.value_head).float().to(device).requires_grad_(True)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    g, best, curve = torch.Generator().manual_seed(seed), (np.inf, None), []
    steps = max(1, len(tr) // 512 // CHECKS)
    for _ in range(HEAD_EPOCHS):
        for n, j in enumerate(tr[torch.randperm(len(tr), generator=g)].split(512), 1):
            loss = bce(head(x[j.to(device)]).squeeze(-1), z[j].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            if n % steps == 0:
                with torch.no_grad():
                    v = float(bce(head(xs).squeeze(-1).cpu(), zs))
                curve.append(round(v, 5))
                if v < best[0]:
                    best = (v, {k: t.detach().cpu().clone() for k, t in head.state_dict().items()})
    return *best, curve


def fit_full(path, data, tr, se, zs, lr, seed, device):
    net = load(path, device).requires_grad_(True)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    g, best, curve = np.random.default_rng(seed), (np.inf, None), []
    torch.manual_seed(seed)
    steps = max(1, len(tr) // 512 // CHECKS)
    for _ in range(FULL_EPOCHS):
        order = g.permutation(tr)
        for n, s in enumerate(range(0, len(order), 512), 1):
            net.train()
            j = order[s:s + 512]
            loss = bce(net(obs(data, j, device), aux=False)["win_logit"], targets(data, j).to(device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            if n % steps == 0:
                v = float(bce(logits(net, data, se, device), zs))
                curve.append(round(v, 5))
                if v < best[0]:
                    best = (v, {k: t.detach().cpu().clone() for k, t in net.state_dict().items()})
    return *best, curve


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["fit", "score"])
    ap.add_argument("--net", type=Path, required=True)
    ap.add_argument("--dumps", type=Path, nargs="+", required=True)
    ap.add_argument("--critics", type=Path, nargs="*", default=[])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args()
    data, dropped = read(a.dumps)
    tr, se, ga = split(data)
    net = load(a.net, a.device).eval()
    base = logits(net, data, np.arange(len(data["z"])), a.device)
    zt, zs, zg = (targets(data, i) for i in (tr, se, ga))
    ab = platt(base[tr], zt)
    flat = ab[0] * base[ga] + ab[1]
    report = {"rows": [len(tr), len(se), len(ga)], "pairs": [len(np.unique(data["gpair"][i])) for i in (tr, se, ga)], "dropped_nan": dropped,
              "mean_score": float(data["z"].mean()), "recalibration": ab, "gate_logloss": {"original": float(bce(base[ga], zg)), "recalibrated": float(bce(flat, zg))},
              "recalibrated_vs_original": gain(base[ga], flat, zg, data["gpair"][ga])}

    def judge(new):
        return {"logloss": float(bce(new, zg)), "vs_original": gain(base[ga], new, zg, data["gpair"][ga]),
                "vs_recalibrated": gain(flat, new, zg, data["gpair"][ga]), "mean_abs_dp": float((new.sigmoid() - base[ga].sigmoid()).abs().mean())}

    if a.mode == "score":
        report["critics"] = {c.name: judge(logits(load(c, a.device), data, ga, a.device)) for c in a.critics}
        a.report.write_text(json.dumps(report, indent=1) + "\n")
        return
    x, xs = features(net, data, tr, a.device), features(net, data, se, a.device)
    every, runs = torch.arange(len(tr)), []
    for lr in HEAD_LR:
        loss, state, curve = fit_head(net, x, zt, every, xs, zs, lr, 0, a.device)
        runs.append({"recipe": "head", "lr": lr, "select": loss, "curve": curve, "state": state})
        print("head", lr, loss, flush=True)
    for lr in FULL_LR:
        loss, state, curve = fit_full(a.net, data, tr, se, zs, lr, 0, a.device)
        runs.append({"recipe": "full", "lr": lr, "select": loss, "curve": curve, "state": state})
        print("full", lr, loss, flush=True)
    report["select_logloss_original"] = float(bce(base[se], zs))
    report["runs"] = [{k: v for k, v in r.items() if k != "state"} for r in runs]

    def critic(r):
        out = load(a.net, a.device)
        sd = out.state_dict()
        for k, v in r["state"].items():
            sd[k if r["recipe"] == "full" else f"value_head.{k}"].copy_(v)
        return out.eval()

    for recipe in ("head", "full"):  # both are judged; the one with the lower select loss is the critic
        r = min((r for r in runs if r["recipe"] == recipe), key=lambda r: r["select"])
        report[f"gate_{recipe}"] = {"lr": r["lr"], **judge(logits(critic(r), data, ga, a.device))}
    best = min(runs, key=lambda r: r["select"])
    out = critic(best)
    before, after = net.state_dict(), out.state_dict()
    changed = [k for k in before if not torch.equal(before[k], after[k])]
    assert changed and (best["recipe"] == "full" or all(k.startswith("value_head.") for k in changed)), changed
    final = report[f"gate_{best['recipe']}"]
    # would more games help? the chosen recipe again on a tenth and a third of the train pairs
    ids = np.unique(data["gpair"][tr])
    order = np.random.default_rng(1).permutation(ids)
    report["learning_curve"] = {}
    for share in (.1, 1 / 3):
        sub = np.flatnonzero(np.isin(data["gpair"][tr], order[:int(share * len(ids))]))
        got = (fit_head(net, x, zt, torch.from_numpy(sub), xs, zs, best["lr"], 0, a.device) if best["recipe"] == "head"
               else fit_full(a.net, data, tr[sub], se, zs, best["lr"], 0, a.device))
        report["learning_curve"][f"{share:.2f}"] = judge(logits(critic({"recipe": best["recipe"], "state": got[1]}), data, ga, a.device))["vs_original"]
    report["learning_curve"]["1.00"] = final["vs_original"]
    report.update(chosen={"recipe": best["recipe"], "lr": best["lr"], "changed_tensors": len(changed), **final},
                  gate_passed=bool(all(final[k]["ci95"][0] > 0 and final[k]["gain"] >= MIN_GAIN for k in ("vs_original", "vs_recalibrated"))
                                   and final["mean_abs_dp"] >= MIN_DP))
    save(out, a.out, critic_fit={k: v for k, v in report.items() if k != "runs"})
    a.report.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
