"""Does depth limit what our network can judge? (PREREG.md) The deployed network plays itself without end; several networks learn from the same games, every position once, who won it and what the player would do.
Then all are frozen and scored on new games.
python -m scripts.netv2_depth.probe --teacher NET --early NET --out DIR --positions N --test-games N [--workers 8]"""
import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from porygon.fastenv import FastEnv
from porygon.fastenv_v2 import FastCollector
from porygon.v2.model import Net, batch_to_tensors, load, model_keys, save
from porygon.v2.workers import OBS, Packer
from scripts.netv2_depth.grow import grow


class Games(FastCollector):
    """Whole finished games: [(packed observation, seat result)] instead of rollouts."""

    def __init__(self, *a, **k):
        self.lines, self.done, self.result = defaultdict(list), [], {}
        super().__init__(*a, **k)

    def _receive(self, b):
        for i in range(len(b)):
            if b.flags[i] & 2:
                self.result[int(b.slot[i])] = int(b.win[i])
        super()._receive(b)
        for s in [s for s in self.result if s % 2 == 0 and s + 1 in self.result]:
            rows = [(o, (self.result[t] + 1) / 2) for t in (s, s + 1) for o in self.lines.pop(t, [])]
            del self.result[s], self.result[s + 1]
            if rows:
                self.done.append(rows)

    def _restart(self, w, why):
        for s in range(w * self.env.span, (w + 1) * self.env.span):  # the abandoned games have no winner
            self.lines.pop(s, None)
            self.result.pop(s, None)
        super()._restart(w, why)

    def _close(self, key, tr, next_value, done):
        self.lines[key].append(tr[OBS])  # nothing else is kept: no rollout is ever taken


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--teacher", required=True)
    a.add_argument("--early", required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--positions", type=int, required=True)
    a.add_argument("--test-games", type=int, required=True)
    a.add_argument("--workers", type=int, default=8)
    a.add_argument("--battles", type=int, default=48)
    a.add_argument("--batch", type=int, default=4096)
    a.add_argument("--pool", type=int, default=200_000, help="positions waiting, from which each batch is drawn at random")
    a.add_argument("--layers", type=int, default=8)
    a.add_argument("--lr-old", type=float, default=7e-5)
    a.add_argument("--lr-new", type=float, default=3e-4)
    a.add_argument("--seed", type=int, default=8271217)
    a = a.parse_args()
    a.out.mkdir(parents=True)
    dev = "cuda"
    torch.set_float32_matmul_precision("high")
    teacher, early = load(a.teacher, dev), load(a.early, dev)
    cfg, gen = dict(teacher.cfg), teacher.gen
    tables = {k: getattr(teacher, f"ent_{k}").table for k in ("species", "moves", "items", "abilities")}

    def scratch(layers, seed):
        torch.manual_seed(seed)
        return Net(gen, tables=tables, **{**cfg, "n_layers": layers}).to(dev)

    arms = {"late4": (load(a.teacher, dev), a.lr_old), "late8": (grow(load(a.teacher), a.layers).to(dev), a.lr_old), "early4": (load(a.early, dev), a.lr_old),
            "new4": (scratch(cfg["n_layers"], 1), a.lr_new), "new8": (scratch(a.layers, 1), a.lr_new)}
    frozen = {"teacher": teacher, "early as it is": early}
    opts = {n: torch.optim.AdamW(net.param_groups(.01), lr=lr, betas=(.9, .999), eps=1e-5, fused=True) for n, (net, lr) in arms.items()}
    packer, keys = Packer(gen), model_keys(gen)
    teacher.compile_damage()
    print({n: sum(p.numel() for p in net.parameters()) for n, (net, _) in arms.items()}, flush=True)

    @torch.no_grad()
    def act(batch):
        t = batch_to_tensors(batch, dev, keys=keys)
        out = teacher(t, teacher.damage_features(t), aux=False)
        p = torch.softmax(out["logits"].float(), -1)
        x = torch.multinomial(p, 1).squeeze(1).cpu().numpy()
        return x, np.zeros(len(x), np.float32), np.zeros(len(x), np.float32), p.cpu().numpy()

    env = FastEnv("gen9randombattle", a.workers, a.battles, seed=a.seed, encoder="v2", shaping=(0., 0., 0.))
    env.restart_dead = True
    games = Games(env, packer, act, id_dropout=False, seed=a.seed)

    def tensors(rows):
        x = batch_to_tensors(packer.unpack([r[0] for r in rows], keys=keys), dev)
        return x, torch.tensor([r[1] for r in rows], dtype=torch.float32, device=dev)

    def loss(net, x, dmg, z, p):
        out = net(x, dmg, aux=False)
        mask = x["action_mask"] > 0
        logp = torch.log_softmax(out["logits"].float(), -1)
        kl = torch.where(mask & (p > 0), p * (torch.log(p.clamp_min(1e-30)) - logp), torch.zeros_like(p)).sum(-1)
        return F.binary_cross_entropy_with_logits(out["win_logit"].float().reshape(-1), z, reduction="none"), kl

    for n, (net, _) in arms.items():  # grown and copied networks must begin as their parent
        net.train()
    rng, waiting, used, step, t0 = np.random.default_rng(a.seed), [], 0, 0, time.time()
    total = a.positions // a.batch
    log, seen, mean = open(a.out / "train.jsonl", "w"), 0, defaultdict(float)
    while step < total:
        while len(waiting) < (a.pool if step + a.pool // a.batch < total else a.batch):
            games.step()
            for g in games.done:
                waiting += g
                seen += 1
            games.done.clear()
            games.episodes.clear()
        rows = []
        for i in rng.choice(len(waiting), a.batch, replace=False):  # drawn without replacement: every position once
            rows.append(waiting[i])
            waiting[i] = None
        waiting = [w for w in waiting if w is not None]
        x, z = tensors(rows)
        with torch.no_grad():
            dmg = teacher.damage_features(x)
            p = torch.softmax(teacher(x, dmg, aux=False)["logits"].float(), -1)
        for n, (net, lr) in arms.items():
            for g in opts[n].param_groups:
                g["lr"] = lr * min(1, (step + 1) / 200) * (.5 + .5 * math.cos(math.pi * step / total))
            v, kl = loss(net, x, dmg, z, p)
            opts[n].zero_grad(set_to_none=True)
            (v.mean() + kl.mean()).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), .5)
            opts[n].step()
            mean[n, "v"] += v.mean().detach()
            mean[n, "kl"] += kl.mean().detach()
        step += 1
        if step == 1 or step % 100 == 0:
            k = 1 if step == 1 else 99 if step == 100 else 100
            line = {"positions": step * a.batch, "games": seen, "s": round(time.time() - t0), **{f"{n} {w}": round(float(s) / k, 5) for (n, w), s in mean.items()}}
            print(json.dumps(line), file=log, flush=True)
            mean.clear()
    for n, (net, _) in arms.items():
        save(net.eval(), a.out / f"{n}.pt", positions=step * a.batch)
    # only finished games were ever trained on, so every game that ends from here on is new to all networks
    fresh, n_games, out = [], 0, open(a.out / "test.jsonl", "w")
    while n_games < a.test_games:
        games.step()
        for g in games.done:
            n_games += 1
            fresh.append(g)
        games.done.clear()
        games.episodes.clear()
        if len(fresh) >= 100 or n_games >= a.test_games:
            rows, at = [r for g in fresh for r in g], np.repeat(np.arange(len(fresh)), [len(g) for g in fresh])
            sums = {}
            with torch.no_grad():
                parts = defaultdict(list)
                for b in range(0, len(rows), a.batch):
                    x, z = tensors(rows[b:b + a.batch])
                    dmg = teacher.damage_features(x)
                    p = torch.softmax(teacher(x, dmg, aux=False)["logits"].float(), -1)
                    for n, net in {**frozen, **{n: m for n, (m, _) in arms.items()}}.items():
                        v, kl = loss(net, x, dmg, z, p)
                        parts[n, "v"].append(v)
                        parts[n, "kl"].append(kl)
                for k, v in parts.items():
                    sums[k] = np.bincount(at, torch.cat(v).double().cpu().numpy(), len(fresh))
            for i, g in enumerate(fresh):
                print(json.dumps({"n": len(g), **{f"{n} {w}": round(float(s[i]), 5) for (n, w), s in sums.items()}}), file=out)
            out.flush()
            fresh = []
    print("played", seen, "games to learn,", n_games, "to score;", round(time.time() - t0), "s", flush=True)
    env.close()


if __name__ == "__main__":
    main()
