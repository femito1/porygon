"""RARE pairs (scripts/netv2_rare): critic-free labels about moves the network dismisses, and the loss that learns them without the prior's shrinkage.

A row (scripts/netv2_rare/roots.py) holds a first-person observation, a rare candidate a, a reference b sampled from the start net S, the paired terminal
difference delta = mean_k (result_a - result_b) in [-1, 1], and S's logit gap d0 = z_S(a) - z_S(b). With u = z(a) - z(b) - d0 the loss is

    u^2 / (2 kappa) - delta * u          (gradient -delta at the start; minimum at u = kappa * delta, the log-odds shift of KL-regularised improvement)

which, unlike the policy gradient, does not carry pi(a): a move at 0.01% is corrected as fast as one at 50%.
Rows are split by game (5% held out, only monitored). They carry no drop_seed: the model then masks no ids, as for S's stored logits."""
from __future__ import annotations

import base64
import glob
import hashlib
import json
import math

import numpy as np
import torch

from porygon.v2.model import batch_to_tensors, model_keys


def _held_out(key: str, frac: float) -> bool:
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 2**32 < frac


class PairSet:
    MONITOR = 4096

    def __init__(self, pattern: str, gen: int, val_frac: float = 0.05, rng: np.random.Generator | None = None):
        self.pattern, self.rng = pattern, np.random.default_rng() if rng is None else rng
        self.paths = sorted(glob.glob(pattern))
        assert self.paths, f"--rare {pattern}: no files match"
        keys = model_keys(gen)
        cols = {k: [] for k in keys}
        a, b, delta, d0, val, self.dropped = [], [], [], [], [], {}
        games = set()

        def drop(why):
            self.dropped[why] = self.dropped.get(why, 0) + 1

        for path in self.paths:
            with open(path) as f:
                cfg = json.loads(f.readline())
                assert cfg["kind"] == "config", f"{path}: no config line"
                dt = np.dtype([(n, np.dtype(t), tuple(s)) for n, t, s in cfg["row"]])
                missing = set(keys) - set(dt.names)
                assert not missing, f"{path}: fields missing {sorted(missing)}"
                pairs = int(cfg["pairs"])
                for line in f:
                    r = json.loads(line)
                    if r["kind"] != "root":
                        continue
                    game = f"{cfg['seed']}:{r['id']}"
                    if game in games:
                        drop("duplicate game")
                        continue
                    row = np.frombuffer(base64.b64decode(r["obs"]), dtype=dt)
                    if len(row) != 1:
                        drop("bad observation")
                        continue
                    mask = row["action_mask"][0]
                    ends = r.get("ends") or {}
                    if r["a"] == r["b"] or not (mask[r["a"]] > 0 and mask[r["b"]] > 0):
                        drop("actions")
                        continue
                    if not (math.isfinite(r["d0"]) and len(r["ra"]) == len(r["rb"]) == pairs):
                        drop("values")
                        continue
                    r["delta"] = float(np.mean(r["ra"]) - np.mean(r["rb"]))  # recomputed from the results; the stored value is not trusted
                    if any(ends.get(str(x), [0, 1])[1] != 0 or ends.get(str(x), [0, 1])[0] != pairs for x in (r["a"], r["b"])):
                        drop("refused or unfinished")  # the forced first choice was refused in a world, or a battle did not end
                        continue
                    games.add(game)
                    for k in keys:
                        cols[k].append(row[k][0])
                    a.append(r["a"])
                    b.append(r["b"])
                    delta.append(r["delta"])
                    d0.append(r["d0"])
                    val.append(_held_out(game, val_frac))
        assert a, f"--rare {pattern}: no usable rows ({self.dropped})"
        self.data = {k: np.stack(v) for k, v in cols.items()}
        self.data.update(rare_a=np.array(a, np.int64), rare_b=np.array(b, np.int64), rare_delta=np.array(delta, np.float32),
                         rare_d0=np.array(d0, np.float32))
        val = np.array(val)
        self.train_idx, self.val_idx = np.flatnonzero(~val), np.flatnonzero(val)
        assert len(self.train_idx), "--rare: no training rows"
        pick = np.random.default_rng(0)
        self.monitor = {s: np.sort(pick.choice(ix, min(self.MONITOR, len(ix)), replace=False))
                        for s, ix in (("val", self.val_idx), ("train", self.train_idx)) if len(ix)}

    def summary(self) -> str:
        d = self.data["rare_delta"]
        return (f"{self.pattern}: {len(self.paths)} files, {len(self.train_idx):,} train / {len(self.val_idx):,} held-out rows; "
                f"delta mean {d.mean():+.4f}, positive {np.mean(d > 0):.3f}, negative {np.mean(d < 0):.3f}; dropped {self.dropped}")

    def rows(self, idx: np.ndarray) -> dict[str, np.ndarray]:
        return {k: v[idx] for k, v in self.data.items()}

    def sample(self, n: int) -> dict[str, np.ndarray]:
        return self.rows(self.train_idx[self.rng.integers(0, len(self.train_idx), n)])


def rare_loss(logits: torch.Tensor, batch: dict, kappa: float) -> tuple[torch.Tensor, torch.Tensor]:
    """(mean loss, u per row). Logits are the raw (temperature 1) policy logits over all actions."""
    z = logits.float()
    a, b = batch["rare_a"].long()[:, None], batch["rare_b"].long()[:, None]
    u = (z.gather(1, a) - z.gather(1, b)).squeeze(1) - batch["rare_d0"].float()
    d = batch["rare_delta"].float()
    return (u * u / (2 * kappa) - d * u).mean(), u


def rare_metrics(net, pairs: PairSet, kappa: float, device, amp: bool) -> dict[str, float]:
    """diag/rare_{val,train}_{loss,u,agree,pa} on fixed rows (eval mode, no grad; the net is left in train mode). agree: mean sign(u) sign(delta) over rows
    with delta != 0 (0 at the start, since u = 0 there). pa: mean probability of the candidate a."""
    st = {}
    net.eval()
    with torch.no_grad():
        for split, idx in pairs.monitor.items():
            out_l, out_u, out_p = [], [], []
            for c in range(0, len(idx), 1024):
                bt = batch_to_tensors(pairs.rows(idx[c:c + 1024]), device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    out = net({k: v for k, v in bt.items() if not k.startswith("rare_")}, aux=False)
                loss, u = rare_loss(out["logits"], bt, kappa)
                logits = out["logits"].float().masked_fill(bt["action_mask"] <= 0, float("-inf"))
                out_p.append(torch.softmax(logits, -1).gather(1, bt["rare_a"].long()[:, None]).squeeze(1))
                out_l.append(loss * len(u))
                out_u.append(torch.stack([u, bt["rare_delta"].float()], 1))
            ud = torch.cat(out_u)
            nz = ud[:, 1] != 0
            st[f"diag/rare_{split}_loss"] = (torch.stack(out_l).sum() / len(ud)).item()
            st[f"diag/rare_{split}_u"] = ud[:, 0].mean().item()
            st[f"diag/rare_{split}_agree"] = (torch.sign(ud[nz, 0]) * torch.sign(ud[nz, 1])).mean().item() if nz.any() else float("nan")
            st[f"diag/rare_{split}_pa"] = torch.cat(out_p).mean().item()
    net.train()
    return st
