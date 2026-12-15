"""Fine-tune a network's policy toward honest one-turn search values (labels.py), keeping its critic where it was.

Target per root: the network's own temperature-1 policy, with the probability mass on the searched menu redistributed in
proportion to prior x exp((Q - max Q) / beta). The tail outside the menu keeps its prior. Loss: cross-entropy to the target
plus value_weight x squared error to the root's original critic value. The last label shard is held out.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from porygon.v2.model import batch_to_tensors, load, save


def targets(prior, menu, q, beta):
    t = prior.astype(np.float64).copy()
    for r in range(len(t)):
        m = menu[r][menu[r] >= 0]
        qs = q[r][:len(m)].astype(np.float64)
        w = t[r, m] * np.exp((qs - qs.max()) / beta)
        t[r, m] = w / w.sum() * t[r, m].sum()
    return (t / t.sum(1, keepdims=True)).astype(np.float32)


def batches(data, idx, size):
    for s in range(0, len(idx), size):
        j = idx[s:s + size]
        yield {k[4:]: v[j] for k, v in data.items() if k.startswith("obs_")}, data["target"][j], data["value"][j]


def evaluate(net, data, idx, device):
    ce, kl, n = 0.0, 0.0, 0
    with torch.no_grad():
        for obs, tgt, _ in batches(data, idx, 1024):
            lp = F.log_softmax(net(batch_to_tensors(obs, device), aux=False)["logits"], -1)
            t = torch.from_numpy(tgt).to(device)
            ce += float(-(t * lp.clamp_min(-1e4)).sum())
            n += len(tgt)
    return ce / n


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--net", type=Path, required=True)
    ap.add_argument("--labels", type=Path, nargs="+", required=True)
    ap.add_argument("--beta", type=float, default=0.02)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--value-weight", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    parts = [dict(np.load(p)) for p in a.labels]
    for k, p in enumerate(parts):
        p["shard"] = np.full(len(p["value"]), k)
    keys = [k for k in parts[0] if k != "errors" and not k.startswith("count_")]
    data = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    data["target"] = targets(data["prior"], data["menu"], data["q"], a.beta)
    assert a.labels[-1].name == "labels7.npz" and len({p.name for p in a.labels}) == len(a.labels)
    held = data["shard"] == len(parts) - 1
    tr, va = np.flatnonzero(~held), np.flatnonzero(held)
    net = load(a.net, a.device)
    report = {"roots_train": int(len(tr)), "roots_val": int(len(va)), "beta": a.beta,
              "target_change": float(0.5 * np.abs(data["target"] - data["prior"]).sum(1).mean()), "val_ce": [evaluate(net, data, va, a.device)]}
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    rng = np.random.default_rng(a.seed)
    for epoch in range(a.epochs):
        net.train()
        for obs, tgt, v0 in batches(data, rng.permutation(tr), a.batch):
            out = net(batch_to_tensors(obs, a.device), aux=False)
            lp = F.log_softmax(out["logits"], -1).clamp_min(-1e4)
            loss = -(torch.from_numpy(tgt).to(a.device) * lp).sum(1).mean()
            loss = loss + a.value_weight * ((out["value"] + 1) / 2 - torch.from_numpy(v0).float().to(a.device)).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        report["val_ce"].append(evaluate(net, data, va, a.device))
        print(json.dumps(report), flush=True)
    save(net, a.out, distill=report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
