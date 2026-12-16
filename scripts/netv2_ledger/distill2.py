"""Fine-tune a network's policy toward the playout search (deeplabels.py); the critic is held where it was.

Target per root: the network's own temperature-1 policy, with the mass on the searched menu redistributed in proportion to prior x exp((Q - max Q) / beta), Q = the
mean win probability after the last turn over all worlds. Loss: cross-entropy to the target + value_weight x squared error to the original critic. The last `--held`
files are held out; the epoch with the lowest held-out cross-entropy is kept. Every tenth of an epoch is reported, so that under- and overfitting can be seen."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from porygon.v2.model import batch_to_tensors, load, save
from porygon.v2.spec import v21_view


def read(files):
    parts = [np.load(f) for f in files]
    row = np.dtype([(n, d, tuple(s[0]) if s else ()) for n, d, *s in json.loads(str(parts[0]["fields"]))])
    data = {k: np.concatenate([p[k] for p in parts]) for k in ("obs", "prior", "value", "menu", "q", "win")}
    data["file"] = np.repeat(np.arange(len(parts)), [len(p["value"]) for p in parts])
    data["obs"] = np.ascontiguousarray(data["obs"]).view(row).reshape(-1)
    return data


def targets(prior, menu, q, beta):
    m = menu >= 0
    p = np.where(m, np.take_along_axis(prior, np.maximum(menu, 0), 1), 0).astype(np.float64)
    q = np.where(m, np.nan_to_num(q, nan=-np.inf), -np.inf)
    w = p * np.exp((q - q.max(1, keepdims=True)) / beta)
    new = w / w.sum(1, keepdims=True) * p.sum(1, keepdims=True)
    t = prior.astype(np.float64).copy()
    r, c = np.nonzero(m)
    t[r, menu[r, c]] = new[r, c]
    return (t / t.sum(1, keepdims=True)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--net", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True, help="folder of K.npz")
    ap.add_argument("--files", type=int, required=True, help="use 0.npz ... (files - 1).npz")
    ap.add_argument("--held", type=int, default=20)
    ap.add_argument("--train-files", type=int, default=None, help="train on the first so many only (a learning curve)")
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--value-weight", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    files = [a.labels / f"{k}.npz" for k in range(a.files)]
    files = [f for f in files if f.exists()]
    assert len(files) >= .98 * a.files and all((a.labels / f"{k}.npz").exists() for k in range(a.files - a.held, a.files))
    d = read(files)
    number = np.array([int(f.stem) for f in files])[d["file"]]
    held = number >= a.files - a.held
    tr = np.flatnonzero(~held & (number < (a.train_files or a.files)))
    va = np.flatnonzero(held)
    d["target"] = targets(d["prior"], d["menu"], d["q"][:, :, :, -1].mean(2), a.beta)
    net = load(a.net, a.device)
    visible = getattr(net, "own_tera_visible", False)

    def batch(j):
        obs = {n: d["obs"][n][j].copy() for n in d["obs"].dtype.names}
        return batch_to_tensors(obs if visible else v21_view(obs), a.device), torch.from_numpy(d["target"][j]).to(a.device), torch.from_numpy(d["value"][j]).float().to(a.device)

    @torch.no_grad()
    def test():
        net.eval()
        s = np.zeros(3)
        for b in range(0, len(va), 1024):
            j = va[b:b + 1024]
            x, t, v = batch(j)
            o = net(x, aux=False)
            lp = F.log_softmax(o["logits"].float(), -1).clamp_min(-1e4)
            q = torch.from_numpy(np.nan_to_num(d["q"][j][:, :, :, -1].mean(2), nan=0.)).to(a.device)
            menu = torch.from_numpy(d["menu"][j].astype(np.int64)).to(a.device)
            play = torch.where(menu >= 0, torch.gather(torch.softmax(2 * o["logits"].float(), -1), 1, menu.clamp_min(0)), 0)  # temperature 0.5
            s += [float(-(t * lp).sum()), float((play / play.sum(1, keepdim=True) * q).sum()), float((((o["value"] + 1) / 2 - v) ** 2).sum())]
        net.train()
        return {"ce": s[0] / len(va), "search_value_of_policy": s[1] / len(va), "critic_moved": (s[2] / len(va)) ** .5}

    q = d["q"][va][:, :, :, -1].mean(2)
    entropy = float(-(d["target"][va] * np.log(np.maximum(d["target"][va], 1e-30))).sum(1).mean())
    report = {"net": str(a.net), "roots_train": len(tr), "roots_held": len(va), "beta": a.beta, "lr": a.lr, "target_moved": float(.5 * np.abs(d["target"] - d["prior"]).sum(1).mean()),
              "lowest_ce": entropy, "best_search_value": float(np.nanmax(q, 1).mean()), "curve": [{"epoch": 0, **test()}]}
    print(json.dumps(report), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.0)
    g, steps = np.random.default_rng(a.seed), a.epochs * (len(tr) // a.batch)
    best, state, n = report["curve"][0]["ce"], copy.deepcopy(net.state_dict()), 0
    for _ in range(a.epochs):
        order = g.permutation(tr)
        for b in range(0, len(tr) - a.batch + 1, a.batch):
            for group in opt.param_groups:
                group["lr"] = a.lr * min(1, (n + 1) / 100) * (1 - n / steps)
            x, t, v = batch(np.sort(order[b:b + a.batch]))
            o = net(x, aux=False)
            lp = F.log_softmax(o["logits"], -1).clamp_min(-1e4)
            loss = -(t * lp).sum(1).mean() + a.value_weight * ((o["value"] + 1) / 2 - v).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            n += 1
            if n % max(1, steps // (10 * a.epochs)) == 0 or n == steps:
                report["curve"].append({"epoch": round(n * a.batch / len(tr), 2), **test()})
                print(json.dumps(report["curve"][-1]), flush=True)
                if report["curve"][-1]["ce"] < best:
                    best, state = report["curve"][-1]["ce"], copy.deepcopy(net.state_dict())
    report["kept_ce"] = best
    net.load_state_dict(state)
    net.eval()
    save(net, a.out, distill=report)
    a.out.with_suffix(".json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
