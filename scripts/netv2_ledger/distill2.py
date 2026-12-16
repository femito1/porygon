"""Fine-tune a network's policy toward the playout search (deeplabels.py); the critic is held where it was.

Target per root: the network's own temperature-1 policy, with the mass on the searched menu redistributed in proportion to prior x exp((Q - max Q) / beta). Q = the mean win
probability after the last turn over all worlds, each move's difference from the others shrunk by its reliability (from the two halves of the worlds, on training roots only).
Loss: cross-entropy to the target + value_weight x squared error to the original critic. The last `--held` files are held out: the first half of them picks the checkpoint
(highest gain), the second half is looked at once, at the end. Gain = expected Q of the student's temperature-0.5 policy minus the parent's, over the menu."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from porygon.v2.model import batch_to_tensors, load, save


def read(files):
    parts = [np.load(f) for f in files]
    row = np.dtype([(n, d, tuple(s[0]) if s else ()) for n, d, *s in json.loads(str(parts[0]["fields"]))])
    data = {k: np.concatenate([p[k] for p in parts]) for k in ("obs", "prior", "value", "menu", "q", "win", "game", "worlds")}
    n = data["worlds"].astype(np.float64)
    half = np.stack([np.ceil(n / 2), np.floor(n / 2)], 1)[:, None] / n[:, None, None]
    data["halves"] = data.pop("q")[:, :, :, -1].astype(np.float64)  # after the last turn
    data["q"] = (data["halves"] * half).sum(2)
    assert (np.isfinite(data["q"]) == (data["menu"] >= 0)).all()
    data["file"] = np.repeat(np.arange(len(parts)), [len(p["value"]) for p in parts])
    data["obs"] = np.ascontiguousarray(data["obs"]).view(row).reshape(-1)
    return data


def reliability(prior, menu, halves):
    """Reliability of the pooled estimate of a move's difference from the menu's prior-weighted mean: 2r / (1 + r) (Spearman-Brown), r = correlation of the halves."""
    m = menu >= 0
    p = np.where(m, np.take_along_axis(prior, np.maximum(menu, 0), 1), 0)
    p = p / p.sum(1, keepdims=True)
    h = np.where(m[:, :, None], halves, 0)
    d = (h - (p[:, :, None] * h).sum(1, keepdims=True))[m]
    r = float((d[:, 0] * d[:, 1]).mean() / np.sqrt((d[:, 0] ** 2).mean() * (d[:, 1] ** 2).mean()))
    return 2 * r / (1 + r)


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
    ap.add_argument("--at-least", type=int, default=200, help="files that must be there")
    ap.add_argument("--train-files", type=int, default=None, help="train on the first so many only (a learning curve)")
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--value-weight", type=float, default=1.0)
    ap.add_argument("--parts", choices=("all", "top"), default="all", help="top: only the policy head and the last block")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    files = [a.labels / f"{k}.npz" for k in range(a.files)]
    files = [f for f in files if f.exists()]
    assert len(files) >= a.at_least and all((a.labels / f"{k}.npz").exists() for k in range(a.files - a.held, a.files))
    d = read(files)
    number = np.array([int(f.stem) for f in files])[d["file"]]
    tr = np.flatnonzero(number < min(a.train_files or a.files, a.files - a.held))
    pick = np.flatnonzero((number >= a.files - a.held) & (number < a.files - a.held // 2))
    final = np.flatnonzero(number >= a.files - a.held // 2)
    shrink = reliability(d["prior"][tr], d["menu"][tr], d["halves"][tr])
    d["target"] = targets(d["prior"], d["menu"], d["q"], a.beta / shrink)  # the same as shrinking the differences of Q
    net = load(a.net, a.device)
    assert not getattr(net, "own_tera_visible", False)  # the saved observations are exactly what such a network got when the labels were made

    def batch(j):
        obs = {n: d["obs"][n][j].copy() for n in d["obs"].dtype.names}
        return batch_to_tensors(obs, a.device), torch.from_numpy(d["target"][j]).to(a.device), torch.from_numpy(d["value"][j]).float().to(a.device)

    @torch.no_grad()
    def test(rows, parent=None):
        net.eval()
        ce, play, moved, prior = [], [], [], []
        for b in range(0, len(rows), 1024):
            j = rows[b:b + 1024]
            x, t, v = batch(j)
            o = net(x, aux=False)
            lp = F.log_softmax(o["logits"].float(), -1).clamp_min(-1e4)
            ce += (-(t * lp).sum(1)).tolist()
            play.append(torch.softmax(2 * o["logits"].float(), -1).cpu().numpy())  # temperature 0.5, as the raw network plays
            moved += (((o["value"] + 1) / 2 - v) ** 2).tolist()
            prior.append(np.abs(lp.exp().cpu().numpy() - d["prior"][j]).max(1))
        net.train()
        play = np.concatenate(play)
        out = {"ce": float(np.mean(ce)), "critic_moved": float(np.mean(moved)) ** .5}
        if parent is None:  # the network before training: it must be the one that made the labels
            assert np.concatenate(prior).max() < .02 and out["critic_moved"] < .003, "not the network of the labels"
            return out, play
        m = d["menu"][rows] >= 0
        at = np.maximum(d["menu"][rows], 0)
        a1, a0 = (np.where(m, np.take_along_axis(z, at, 1), 0) for z in (play, parent))
        q = np.where(m, d["q"][rows], 0)
        mass = a0.sum(1)
        diff = mass * ((a1 / a1.sum(1, keepdims=True) - a0 / mass[:, None]) * q).sum(1)
        best = mass * (np.where(m, q, -1).max(1) - (a0 / mass[:, None] * q).sum(1))
        game = d["file"][rows] * 10000 + d["game"][rows]
        sums = np.array([(diff[game == g].sum(), (game == g).sum()) for g in np.unique(game)])
        mean = diff.mean()
        se = float(np.sqrt(((sums[:, 0] - mean * sums[:, 1]) ** 2).sum()) / len(diff))  # decisions of one game belong together
        return {**out, "gain": float(mean), "gain_95": [float(mean - 1.96 * se), float(mean + 1.96 * se)], "gain_possible": float(best.mean()),
                "menu_mass_moved": float((a1.sum(1) - mass).mean())}, play

    entropy = {n: float(-(d["target"][r] * np.log(np.maximum(d["target"][r], 1e-30))).sum(1).mean()) for n, r in (("pick", pick), ("final", final))}
    (_, parent), (_, parent_final) = test(pick), test(final)
    start = {"pick": test(pick, parent)[0], "final": test(final, parent_final)[0]}
    report = {"net": str(a.net), "settings": {k: v for k, v in vars(a).items() if isinstance(v, int | float | str)}, "roots_train": len(tr), "roots_pick": len(pick), "roots_final": len(final),
              "reliability": shrink, "target_moved": float(.5 * np.abs(d["target"] - d["prior"]).sum(1).mean()), "lowest_ce": entropy, "start": start, "curve": []}
    print(json.dumps(report), flush=True)
    if a.parts == "top":
        last = max(int(n.split(".")[1]) for n, _ in net.named_parameters() if n.startswith("blocks."))
        for n, p in net.named_parameters():
            p.requires_grad_(n.startswith(("policy_head.", f"blocks.{last}.")))
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    g, steps = np.random.default_rng(a.seed), a.epochs * (len(tr) // a.batch)
    best, state, n = 0.0, copy.deepcopy(net.state_dict()), 0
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
                report["curve"].append({"epoch": round(n * a.batch / len(tr), 2), **test(pick, parent)[0]})
                print(json.dumps(report["curve"][-1]), flush=True)
                if report["curve"][-1]["gain"] > best:
                    best, state = report["curve"][-1]["gain"], copy.deepcopy(net.state_dict())
    net.load_state_dict(state)
    report["final"] = test(final, parent_final)[0]
    report["ce_gap_closed"] = (start["final"]["ce"] - report["final"]["ce"]) / (start["final"]["ce"] - entropy["final"])
    print(json.dumps({"final": report["final"], "ce_gap_closed": report["ce_gap_closed"]}), flush=True)
    net.eval()
    save(net, a.out, distill=report)
    a.out.with_suffix(".json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
