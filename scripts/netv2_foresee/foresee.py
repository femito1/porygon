"""Can a small network foresee part of the luck, from ordinary games alone (PREREG.md; Codex astra's fourth and fifth answers, DECISION-8.md)?

    foresee.py games --part K ...   decisions for the predictor to learn from (seeds of their own)
    foresee.py fit ...              the predictor B, once, from all parts
    foresee.py screen --pair K ...  the same measurement as scripts/netv2_pairgrad/screen.py: the whole network's policy gradient of a block of 1,024 decisions, with A and with A - B

The learner's ordinary advantage is A. B sees both players' positions as the learner's network sees them, both values, our move probabilities and the move the opponent has already sent in; never our own move or anything that comes after. It is fitted with weight w = 1 - 2 pi(a) + sum pi^2, the squared length of grad log pi(a) at the logits. Used where both sides choose at once and the opponent is a network (itself, a fixed one, an old one); everywhere else B = 0."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from porygon.v2.model import batch_to_tensors, load
from porygon.v2.spec import TERA_OFFSET

from scripts.netv2_pairgrad import screen
from scripts.netv2_pairgrad.screen import Host, Nets, advantages, gradients, reward, rng, sketch

PARTS, PART, FIT0, SEED0 = 32, 16384, 9149500, 9149000   # 32 x 16,384 = 524,288 decisions that B can be used at; seeds 9149500-9149531 and 9149000-9149127
WIDTH, EPOCHS, LR, BATCH = 128, 3, 1e-3, 1024


class Eyes:
    """the learner's network with what it makes of a position: the input of its value head and one vector for each move"""
    def __init__(self, path, device):
        self.net, self.device, self.got = load(path, device).eval(), device, {}
        self.net.value_head.register_forward_pre_hook(lambda _, x: self.got.__setitem__("field", x[0]))
        self.net.policy_head.register_forward_pre_hook(lambda _, x: self.got.__setitem__("moves", x[0]))

    @torch.no_grad()
    def look(self, host, blobs, seeds, chunk=512):
        """[(legal actions, probabilities, value, position vector, move vectors)]"""
        arrays, out, d = host.arrays(blobs), [], self.net.cfg["d_model"]
        for c in range(0, len(blobs), chunk):
            part = {k: v[c:c + chunk] for k, v in arrays.items()} | {"drop_seed": np.asarray(seeds[c:c + chunk], np.int64)}
            y = self.net(batch_to_tensors(part, self.device), aux=False)
            logits, value = y["logits"].float().cpu().numpy().astype(np.float64), y["value"].float().cpu().numpy().reshape(-1)
            field, moves = self.got["field"].float().cpu().numpy(), self.got["moves"][..., :d].float().cpu().numpy()
            for i, mask in enumerate(part["action_mask"]):
                legal = np.flatnonzero(mask)
                w = np.exp(logits[i, legal] - logits[i, legal].max())
                out.append((legal, w / w.sum(), float(value[i]), field[i], moves[i]))
        return out


def place(action):
    """where a move's vector stands among the policy head's 14 candidates"""
    return action if action < 10 else action - TERA_OFFSET + 10


def play(host, nets, eyes, seed, first, count, stats):
    """battles first .. first + count - 1 to their end: {battle: {"foe", "turns": {side: [decision, ...]}}} of the learner's sides, as the training draws them; "x" is what B sees, None where it is not used"""
    made, new, draws = {}, [], {}
    for g in range(first, first + count):
        r = rng(seed, 0, g)
        made[g] = {"foe": nets.draw(r), "turns": {0: [], 1: []}, "open": {}}
        words = lambda: r.integers(0, 65536, size=4).tolist()  # noqa: E731
        new.append({"id": f"{g}", "seed": words(), "teamSeeds": [words(), words()]})
        draws[f"{g}"] = rng(seed, 1, g)
    states = host.call("new", new)
    while states:
        asks, live = defaultdict(list), []
        for s in states:
            if "error" in s:
                raise RuntimeError(f"battle {s['id']}: {s['error']}")  # a battle must not vanish: that would choose among battles
            b = made[int(s["id"])]
            if "terminal" in s:
                for side, d in b["open"].items():
                    d["reward"] = reward(s["winner"], side)
                stats["cut"] += not s["terminal"]
                continue
            live.append(s)
            for d in s["decisions"]:
                own = d["side"] == 0 or b["foe"] == "self"
                row = (s["id"], d["side"], d["obs"], int(draws[s["id"]].integers(1, 2 ** 31 - 1)) if own else 0)
                asks["self" if own else b["foe"]].append(row)
                if not own and s["joint"] and not b["foe"].startswith("bot:"):
                    asks["seen"].append(row)      # the learner's own look at the opponent's position (the opponent's network plays)
        said, drop = {}, {(name, side): ds for who, rows in asks.items() if who == "self" for name, side, _, ds in rows}
        for who, rows in asks.items():
            if who.startswith("bot:"):
                for (name, side, _, _), a in zip(rows, host.call("bot", [{"id": n, "side": k, "name": who[4:]} for n, k, *_ in rows]), strict=True):
                    said[who == "seen", name, side] = a["action"]
                continue
            got = eyes.look(host, [x[2] for x in rows], [x[3] for x in rows]) if who in ("self", "seen") else nets.ask(who, host, [x[2] for x in rows], [x[3] for x in rows])
            for (name, side, _, _), e in zip(rows, got, strict=True):
                said[who == "seen", name, side] = e
        step = []
        for s in live:
            name, b = s["id"], made[int(s["id"])]
            g, acts = draws[name], {}
            for d in s["decisions"]:
                e = said[False, name, d["side"]]
                if isinstance(e, int):  # a simple bot
                    acts[d["side"]] = e if e >= 0 else int(g.choice(np.flatnonzero(host.arrays([d["obs"]])["action_mask"][0])))
                else:
                    acts[d["side"]] = int(g.choice(e[0], p=e[1]))
            for d in s["decisions"]:
                k = d["side"]
                if not (k == 0 or b["foe"] == "self"):
                    continue
                legal, pi, value, field, _ = said[False, name, k]
                q = np.zeros(14, np.float32)
                q[[place(a) for a in legal]] = pi
                square = float((pi ** 2).sum())
                t = {"obs": d["obs"], "drop": drop[name, k], "action": acts[k], "value": value, "reward": 0.0, "foe": b["foe"], "w": 1 - 2 * float(pi[list(legal).index(acts[k])]) + square, "W": 1 - square, "x": None}
                them = said.get((b["foe"] != "self", name, 1 - k)) if s["joint"] else None
                if them is not None and not isinstance(them, int):
                    sent = np.zeros(14, np.float32)
                    sent[place(acts[1 - k])] = 1
                    t["x"] = np.concatenate([field, them[3], [value, them[2]], q, sent, them[4][place(acts[1 - k])]]).astype(np.float16)
                b["turns"][k].append(t)
                b["open"][k] = t
            step.append({"id": name, "choices": [{"side": x, "action": acts[x]} for x in sorted(acts)]})
        states = host.call("step", step)
    return made


def rows_of(made):
    """all of the learner's decisions in the order of battles, sides and turns, with their ordinary advantages"""
    out = []
    for g in sorted(made):
        for side in (0, 1):
            turns = made[g]["turns"][side]
            if turns:
                for t, a in zip(turns, advantages([t["value"] for t in turns], [t["reward"] for t in turns])[0]):
                    t["whole"] = float(a)
                    out.append(t)
    return out


def games(host, nets, eyes, a):
    """one part of the decisions to learn from: whole battles until PART decisions are there"""
    out = a.out / f"part-{a.part:02d}.npz"
    if out.exists():
        return
    stats, t0, x, y, w, first = defaultdict(int), time.time(), [], [], [], 0
    while len(y) < a.size:
        for t in rows_of(play(host, nets, eyes, a.seed0_fit + a.part, first, 60, stats)):
            stats["all"] += 1
            if t["x"] is not None:
                x.append(t["x"]), y.append(t["whole"]), w.append(t["w"])
        first += 60
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, x=np.stack(x[:a.size]), y=np.array(y[:a.size], np.float32), w=np.array(w[:a.size], np.float32))
    tmp.rename(out)
    print(json.dumps({"part": a.part, "battles": first, "seconds": round(time.time() - t0), **stats}), flush=True)


class Predictor(torch.nn.Module):
    def __init__(self, n):
        super().__init__()
        self.register_buffer("mean", torch.zeros(n))
        self.register_buffer("sd", torch.ones(n))
        self.net = torch.nn.Sequential(torch.nn.Linear(n, WIDTH), torch.nn.GELU(), torch.nn.Linear(WIDTH, WIDTH), torch.nn.GELU(), torch.nn.Linear(WIDTH, 1))

    def forward(self, x):
        return self.net((x.float() - self.mean) / self.sd).squeeze(-1)


def fit(a):
    """three passes of AdamW over the decisions, weighted squares; nothing is chosen, nothing is stopped early"""
    parts = [np.load(a.out / f"part-{k:02d}.npz") for k in range(a.parts)]
    x, y, w = (torch.from_numpy(np.concatenate([p[k] for p in parts])).to(a.device if k != "x" else "cpu") for k in "xyw")
    torch.manual_seed(9149400)
    b = Predictor(x.shape[1]).to(a.device)
    with torch.no_grad():  # in chunks: the columns are half precision
        m = sum(c.float().sum(0, dtype=torch.float64) for c in x.split(65536)) / len(x)
        v = sum(((c.double() - m) ** 2).sum(0) for c in x.split(65536)) / len(x)
        b.mean.copy_(m.float()), b.sd.copy_(v.sqrt().clamp(min=1e-3).float())
    opt, g, log = torch.optim.AdamW(b.parameters(), lr=LR), torch.Generator().manual_seed(9149401), []
    for epoch in range(EPOCHS):
        total = 0.0
        for idx in torch.randperm(len(y), generator=g).split(BATCH):
            loss = (w[idx.to(w.device)] * (y[idx.to(y.device)] - b(x[idx].to(a.device))) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        log.append(total / len(y))
    plain = float((w * y ** 2).mean())
    torch.save({"state": b.state_dict(), "n": x.shape[1], "decisions": len(y)}, a.out / "B.tmp")
    os.replace(a.out / "B.tmp", a.out / "B.pt")
    print(json.dumps({"decisions": len(y), "inputs": x.shape[1], "weighted_square_of_A": plain, "loss_by_pass": log}), flush=True)


def pair(host, nets, eyes, actor, b, a, k):
    done = a.out / f"pair-{k:03d}.npz"
    if done.exists():
        return
    stats, t0, g, rows = defaultdict(int), time.time(), [], []
    for seed in (a.seed0 + 2 * k, a.seed0 + 2 * k + 1):
        got, first = [], 0
        while len(got) < screen.NEED:
            n = a.battles if first == 0 else 6
            got += rows_of(play(host, nets, eyes, seed, first, n, stats))
            first += n
        got = got[:screen.NEED]
        use = [t for t in got if t["x"] is not None]
        with torch.no_grad():
            say = b(torch.from_numpy(np.stack([t["x"] for t in use])).to(a.device)).cpu().numpy()
        for t in got:
            t.update(B=0.0, b=t["action"], c_other=0.0, c_real=t["whole"])
        for t, z in zip(use, say, strict=True):
            t.update(B=float(z), c_real=t["whole"] - float(z))
        stats["used"] += len(use)
        stats["decisions"] += len(got)
        rows.append(got)
        g.append(gradients(actor, host, got, a.device))
    stats["seconds"] = round(time.time() - t0, 1)
    dist = [float((g[0][m].double() - g[1][m].double()).square().sum()) for m in (0, 1)]
    assert np.isfinite(dist).all() and min(dist) > 0
    cols = {n: np.array([[t[n] for t in r] for r in rows], np.float32) for n in ("whole", "B", "w", "W", "value")}
    tmp = done.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, dist=dist, norms=[[float(x.double().square().sum()) for x in y] for y in g], sketch=np.stack([[sketch(x) for x in y] for y in g]), foes=np.array([[t["foe"] for t in r] for r in rows]),
                        used=np.array([[t["x"] is not None for t in r] for r in rows]), stats=json.dumps(stats), **cols)
    tmp.rename(done)
    print(json.dumps({"pair": k, **stats}), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    q = ap.add_argument
    q("what", choices=("games", "fit", "screen")), q("--out", type=Path, required=True), q("--net", type=Path), q("--pool", type=Path), q("--device", default="cuda")
    q("--part", type=int, nargs="+", default=[]), q("--pair", type=int, nargs="+", default=[]), q("--parts", type=int, default=PARTS), q("--size", type=int, default=PART)
    q("--seed0", type=int, default=SEED0), q("--seed0-fit", type=int, default=FIT0), q("--battles", type=int, default=30)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.what == "fit":
        fit(a)
        return
    nets, eyes = Nets(a.net, a.pool, a.device), Eyes(a.net, a.device)
    with subprocess.Popen([os.environ.get("PORYGON_NODE", "node"), "--max-old-space-size=3000", str(Path(screen.__file__).with_name("host.js"))], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        host = Host(proc)
        if a.what == "games":
            for part in a.part:
                a.part = part
                games(host, nets, eyes, a)
        else:
            z = torch.load(a.out / "B.pt", map_location=a.device)
            b, actor = Predictor(z["n"]).to(a.device), load(a.net, a.device)
            b.load_state_dict(z["state"])
            for k in a.pair:
                pair(host, nets, eyes, actor, b, a, k)
        proc.stdin.close()


if __name__ == "__main__":
    main()
