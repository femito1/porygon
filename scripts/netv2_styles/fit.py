"""Does an opponent have a style, and does it show within a game? (PREREG.md)
A style is a vector: the chance of an order in our opponent model (mean of both networks, per drawn team) times exp(style . features of the order). Styles are spread normally; the mean and the spread per
feature are fitted on the games of the OTHER opponents, by the probability of whole games (so the spread is only wide where the orders of one game agree with each other). Scored are the orders of the
left-out opponent's test games, one after the other, each given only the orders before it.
python -m scripts.netv2_styles.fit FIT_PARTS TEST_PARTS|half [--fake static|personal|none]"""
import argparse
import glob
import gzip
import json
import re
from collections import defaultdict

import numpy as np
import torch
from poke_env.data import GenData

FEATURES = ("switch", "switch to new", "tera", "pivot", "setup", "heal", "side", "status", "stall", "priority", "power", "repeat", "switch again", "sharpness", "human")
EPS, NONE, DRAWS, D = .05, .02, 4096, len(FEATURES)
MOVES = GenData.from_gen(9).moves


def kind(move):
    m, f = MOVES.get(move, {}), np.zeros(D)
    if m.get("selfSwitch"):
        f[3] = 1
    if m.get("category") == "Status":
        up = {**(m.get("boosts") or {}), **((m.get("self") or {}).get("boosts") or {})}
        if m.get("target") == "self" and any(v > 0 for v in up.values()):
            f[4] = 1
        elif m.get("heal") or move in ("rest", "wish", "synthesis", "moonlight", "morningsun", "shoreup", "strengthsap"):
            f[5] = 1
        elif m.get("sideCondition"):
            f[6] = 1
        elif m.get("stallingMove"):
            f[8] = 1
        elif not m.get("selfSwitch"):
            f[7] = 1
    elif m:
        f[9] = m.get("priority", 0) > 0
        f[10] = min(m.get("basePower", 0) or 60, 150) / 100
    return f


KINDS = {}


def tensors(steps):
    """base [S, T, K], features [S, T, K, D], chosen [S, T, K], the same chosen order's uniform chance [S], weight of each team [S, T]; only requests with a choice."""
    rows, last, at = [], None, None
    for s in steps:
        want = tuple(s["order"])
        if max(len(t) for t in s["teams"]) > 1:
            rows.append((s["teams"], want, last if at == s["at"] - 1 else None))
        last, at = want, s["at"]
    if not rows:
        return None
    T, K = max(len(r[0]) for r in rows), max(len(t) for r in rows for t in r[0])
    base, feat, hit = np.zeros((len(rows), T, K)), np.zeros((len(rows), T, K, D)), np.zeros((len(rows), T, K))
    n, there = np.zeros(len(rows)), np.zeros((len(rows), T))
    for i, (teams, want, last) in enumerate(rows):
        n[i] = np.mean([sum((x[0], x[1], x[2]) == want for x in t) / len(t) for t in teams])
        for j, t in enumerate(teams):
            there[i, j] = 1 / len(teams)
            for k, (what, name, tera, p, q) in enumerate(t):
                if what == "switch":
                    f = np.zeros(D)
                    f[0], f[1], f[12] = 1, name == "new", last is not None and last[0] == "switch"
                else:
                    if name not in KINDS:
                        KINDS[name] = kind(name)
                    f = KINDS[name].copy()
                    f[2], f[11] = tera, last is not None and last[:2] == ("move", name)
                base[i, j, k] = (p + q) / 2 + 1e-5
                f[13] = np.log(base[i, j, k])
                f[14] = np.clip(np.log((q + 1e-3) / (p + 1e-3)), -4, 4) / 2
                feat[i, j, k], hit[i, j, k] = f, (what, name, tera) == want
    return [torch.tensor(x, dtype=torch.float32) for x in (base, feat, hit, n, there)]


def loglik(g, styles):
    """[S, draws]: log probability of each order under each style."""
    base, feat, hit, n, there = g
    w = torch.log(base.clamp_min(1e-30))[..., None] + feat @ styles.T
    p = torch.softmax(w.masked_fill((base == 0)[..., None], -1e9), 2)
    p = (there[..., None] * (p * hit[..., None]).sum(2)).sum(1)
    return torch.log((1 - EPS - NONE) * p + EPS * n[:, None] + NONE / 50)  # 2%: an order that no drawn team could give


def running(l):
    """[S, draws] -> [S]: log probability of each order given the ones before it."""
    total = torch.logsumexp(torch.cumsum(l, 0), 1) - np.log(l.shape[1])
    return torch.diff(total, prepend=torch.zeros(1))


def fit(games, spread, steps, seed=0):
    torch.manual_seed(seed)
    mean, width = torch.zeros(D, requires_grad=True), torch.full((D,), -1.5, requires_grad=True)
    opt = torch.optim.Adam([mean, width] if spread else [mean], lr=.03)
    order = np.random.default_rng(seed)
    for step in range(steps):
        for x in opt.param_groups:
            x["lr"] = .03 * min(1, 2 * (1 - step / steps))
        loss = count = 0
        for i in order.choice(len(games), 16, replace=False):
            z = torch.randn(64, D) if spread else torch.zeros(1, D)
            l = loglik(games[i], mean + z * torch.exp(width) if spread else mean[None])
            loss, count = loss - (torch.logsumexp(l.sum(0), 0) - np.log(l.shape[1])), count + len(l)
        loss = loss / count + 1e-3 * (mean ** 2).sum() / 10
        opt.zero_grad()
        loss.backward()
        opt.step()
    return mean.detach(), torch.exp(width).detach() if spread else torch.zeros(D)


def family(foe):
    """Versions of one bot count as one opponent: the first letters of the name."""
    return re.match(r"[A-Za-z]*", foe or "").group().lower() or "unknown"


def load(folder):
    out = []
    for f in sorted(glob.glob(folder + "/*.jsonl.gz")):
        for x in map(json.loads, gzip.open(f, "rt")):
            if (g := tensors(x["steps"])) is not None:
                out.append((x["file"], family(x["foe"]), g))
    names = [x[0] for x in out]
    assert len(names) == len(set(names)), "a game twice"
    return out


def fake(data, how):
    """The same requests with orders drawn from a known truth, to test this file."""
    rng = np.random.default_rng(5)
    fixed = torch.tensor(rng.normal(0, .5, D), dtype=torch.float32)
    for _, foe, g in data:
        g[3] *= 0
        style = {"none": torch.zeros(D), "static": fixed, "personal": torch.tensor(rng.normal(0, .5, D), dtype=torch.float32)}[how]
        base, feat, hit, n, there = g
        for i in range(len(base)):
            j = rng.integers(int((there[i] > 0).sum()))
            w = torch.softmax(torch.log(base[i, j].clamp_min(1e-30)) + feat[i, j] @ style, 0).double().numpy()
            k = rng.choice(len(w), p=w / w.sum())
            hit[i] = feat[i, :, :, :13].eq(feat[i, j, k, :13]).all(-1) & (base[i] > 0)  # all orders of the same kinds count as this one
            n[i] = (hit[i].sum(1) / (base[i] > 0).sum(1).clamp_min(1)) @ there[i]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("fit")
    a.add_argument("test")
    a.add_argument("--fake", choices=("none", "static", "personal"))
    a.add_argument("--steps", type=int, default=400)
    a = a.parse_args()
    torch.set_num_threads(4)
    old = load(a.fit)
    new = load(a.test) if a.test != "half" else None
    if new is None:  # to test this file without any test game
        old, new = old[::2], old[1::2]
    assert not {x[0] for x in old} & {x[0] for x in new}
    if a.fake:
        fake(old, a.fake), fake(new, a.fake)
    result, foes, size, missed = defaultdict(list), sorted({x[1] for x in new}), [], 0
    print(len(old), "games to fit,", len(new), "to score,", sum(len(x[2][0]) for x in new), "orders")
    for foe in foes:
        others, mine = [g for _, f, g in old if f != foe], [g for _, f, g in new if f == foe]
        static, personal = fit(others, False, a.steps), fit(others, True, a.steps)
        print(f"{foe}: fitted on {len(others)} games of others; mean (spread): " + ", ".join(f"{n} {m:+.2f} ({s:.2f})" for n, m, s in zip(FEATURES, *personal, strict=True)))
        torch.manual_seed(1)
        z = torch.randn(DRAWS, D)
        with torch.no_grad():
            for g in mine:
                now = loglik(g, torch.zeros(1, D))[:, 0]
                fixed = loglik(g, static[0][None])[:, 0]
                each = loglik(g, personal[0] + z * personal[1])
                own, crowd = running(each), torch.logsumexp(each, 1) - np.log(len(z))
                w = torch.softmax(each.sum(0), 0)
                size.append(float(1 / (w ** 2).sum()))
                missed += int((g[2].sum((1, 2)) == 0).sum())
                result[foe].append([-float(x.sum()) for x in (now, fixed, crowd, own)] + [len(now)])
    print(f"styles still counting at the end of a game, of {DRAWS}: median {np.median(size):.0f}, 10% below {np.quantile(size, .1):.0f}; orders that no drawn team could give: {missed}")
    rng = np.random.default_rng(0)
    for name, foe in [("ALL", None), *((f, f) for f in foes)]:
        x = np.array([r for f in foes if foe in (None, f) for r in result[f]])
        boot = rng.multinomial(len(x), np.full(len(x), 1 / len(x)), size=4000) @ x
        print(f"{name}: {len(x)} games, log loss per order now {x[:, 0].sum() / x[:, 4].sum():.4f}")
        for label, i, j in (("one style for all, fixed", 1, 0), ("many styles, nothing learnt in the game", 2, 0), ("many styles, learnt in the game", 3, 0), ("  of which the learning", 3, 2), ("  learnt against fixed", 3, 1)):
            z = 100 * (1 - boot[:, i] / boot[:, j])
            print(f"  {label:42s} {100 * (1 - x[:, i].sum() / x[:, j].sum()):+.2f}% [{np.quantile(z, .025):+.2f}, {np.quantile(z, .975):+.2f}]")


if __name__ == "__main__":
    main()
