"""Refit ONLY the value head of a network to the final scores of games (honest.py --dump), keeping every other weight.

Trunk features of each observation are computed once (eval mode); the head is trained on them with binary cross-entropy on
its win logit (value = tanh(win_logit / 2) = 2 sigmoid(win_logit) - 1), Adam, and the epoch with the best held-out log loss is
kept. Rows of pairs >= --val-from in every shard are held out. The saved network differs from the input in value_head.* only
(asserted). python value_fit.py --net NET --dumps D0.npz ... --out OUT (VALUEFIT-PREREG.md)"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from porygon.v2.model import batch_to_tensors, load, save


@torch.no_grad()
def features(net, data, device, size=512):
    got = []
    hook = net.value_head.register_forward_pre_hook(lambda _m, inp: got.append(inp[0].detach().float().cpu()))
    keys = [k for k in data if k.startswith("obs_")]
    for s in range(0, len(data["z"]), size):
        net(batch_to_tensors({k[4:]: data[k][s:s + size] for k in keys}, device), aux=False)
    hook.remove()
    return torch.cat(got)


def logloss(head, x, z):
    with torch.no_grad():
        return float(F.binary_cross_entropy_with_logits(head(x).squeeze(-1).float(), z))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--net", type=Path, required=True)
    ap.add_argument("--dumps", type=Path, nargs="+", required=True)
    ap.add_argument("--val-from", type=int, default=40)
    ap.add_argument("--score-dumps", type=Path, nargs="*", default=[], help="also report held-out log loss on these games")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    def read(paths):
        parts = [dict(np.load(p)) for p in paths]
        d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        keep = ~np.isnan(d["z"])
        return {k: v[keep] for k, v in d.items()}, int((~keep).sum())

    data, dropped = read(a.dumps)
    net = load(a.net, a.device).eval()
    before = {k: v.clone() for k, v in net.state_dict().items()}
    x = features(net, data, a.device)
    z = torch.from_numpy(data["z"].astype(np.float32))
    held = data["pair"] >= a.val_from
    tr = torch.from_numpy(np.flatnonzero(~held))
    va = torch.from_numpy(np.flatnonzero(held))
    head = copy.deepcopy(net.value_head).float().cpu()
    for p in head.parameters():
        p.requires_grad_(True)
    opt = torch.optim.Adam(head.parameters(), lr=a.lr)
    report = {"rows_train": int(len(tr)), "rows_val": int(len(va)), "dropped_nan": dropped, "lr": a.lr,
              "val_logloss": [logloss(head, x[va], z[va])], "train_logloss": [logloss(head, x[tr], z[tr])]}
    best, best_state = report["val_logloss"][0], copy.deepcopy(head.state_dict())
    g = torch.Generator().manual_seed(a.seed)
    for _ in range(a.epochs):
        for j in tr[torch.randperm(len(tr), generator=g)].split(a.batch):
            loss = F.binary_cross_entropy_with_logits(head(x[j]).squeeze(-1), z[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
        report["val_logloss"].append(logloss(head, x[va], z[va]))
        report["train_logloss"].append(logloss(head, x[tr], z[tr]))
        if report["val_logloss"][-1] < best:
            best, best_state = report["val_logloss"][-1], copy.deepcopy(head.state_dict())
    report["best_epoch"] = int(np.argmin(report["val_logloss"]))
    if a.score_dumps:  # the other games' held-out pairs: original head, then the kept fit
        other, _ = read(a.score_dumps)
        held = torch.from_numpy(np.flatnonzero(other["pair"] >= a.val_from))
        xo = features(net, other, a.device)[held]
        zo = torch.from_numpy(other["z"].astype(np.float32))[held]
        fitted = copy.deepcopy(head)
        fitted.load_state_dict(best_state)
        report["other_val_logloss"] = {"original": logloss(copy.deepcopy(net.value_head).float(), xo, zo), "fitted": logloss(fitted, xo, zo), "rows": int(len(held))}
    print(json.dumps(report), flush=True)
    sd = net.state_dict()
    for k, v in best_state.items():
        sd[f"value_head.{k}"].copy_(v.to(sd[f"value_head.{k}"].dtype))
    after = net.state_dict()
    changed = [k for k in before if not torch.equal(before[k], after[k])]
    assert all(k.startswith("value_head.") for k in changed), changed
    report["changed_tensors"] = changed
    save(net, a.out, value_fit=report)


if __name__ == "__main__":
    main()
