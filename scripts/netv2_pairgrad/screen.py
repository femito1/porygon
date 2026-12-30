"""Stage 1 of counterfactual policy learning (PREREG.md): how noisy is the network's policy gradient with ordinary advantages, and with pairs?

    python -m scripts.netv2_pairgrad.screen --net sight-300.pt --pool POOL --pair K --out DIR

One pair K is two blocks (seeds 9147000 + 2K and + 2K + 1) of 1,024 of the learner's decisions from battles of their own, against the training's mixture of opponents. In every block the full gradient of the policy is computed
twice from the same decisions: (a) A grad log pi(a), A the ordinary advantage over the whole battle; (b) where the position is selected, (1 - p)(D_b - D_f) grad log pi(b) + (A - D_real) grad log pi(a), f the favourite, b the
other move, D the advantage's part from the player's next two decisions; one of the two moves is the one really played, the other is played out in a copy of the battle with the same dice, hidden team and opposing choice."""
from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import time
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np
import torch
from porygon.v2.model import batch_to_tensors, load, model_keys
from porygon.v2.spec import v21_view

DTYPES = {"f32": np.float32, "i16": np.int16, "u8": np.uint8}
GAMMA, LAM, CUT, NEED, SEED0 = 0.9999, 0.754, 0.04, 1024, 9147000
U = GAMMA * LAM
SKETCH = 16384


def rng(seed, *key):
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=key))


# ---------------------------------------------------------------- the two estimators, as coefficients of grad log pi

def signal(pi, win):
    """S = (1 - sum pi^2) W (1 - W): where a branch is worth its cost. Known before the action is drawn"""
    return (1 - float((pi ** 2).sum())) * win * (1 - win)


def advantages(values, rewards):
    """(whole advantages, their parts from the first two decisions) of one player's battle: values V(s_t), rewards r_t up to the next decision or the end; nothing follows the last one"""
    v, n = np.asarray(values, float), len(values)
    delta = np.asarray(rewards, float) + GAMMA * np.append(v[1:], 0.0) - v
    a, run = np.zeros(n), 0.0
    for t in range(n - 1, -1, -1):
        run = delta[t] + U * run
        a[t] = run
    return a, delta + U * np.append(delta[1:], 0.0)


def two_steps(v0, steps):
    """D of a played-out branch. steps: [(reward up to the next own decision, its value or None at the end), ...], at most two"""
    d, v, w = 0.0, v0, 1.0
    for r, nxt in steps:
        d += w * (r + (0.0 if nxt is None else GAMMA * nxt) - v)
        if nxt is None:
            break
        v, w = nxt, w * U
    return d


def coefficients(whole, d_real, d_other, real_is_favourite, p):
    """(of grad log pi(other move b), of grad log pi(real move)) of the paired estimator; b is the real move itself if that is not the favourite"""
    d_b, d_f = (d_other, d_real) if real_is_favourite else (d_real, d_other)
    return (1 - p) * (d_b - d_f), whole - d_real


# ---------------------------------------------------------------- battles

class Host:
    def __init__(self, proc):
        self.proc = proc
        self.fields, off = {}, 0
        for n, d, s in self.call("hello"):
            size = int(np.prod(s)) * np.dtype(DTYPES[d]).itemsize
            self.fields[n] = (DTYPES[d], tuple(s), off, size)
            off += size
        self.size = off
        assert set(model_keys(9)) <= set(self.fields)

    def call(self, op, batch=None):
        if batch is not None and not batch:
            return []
        self.proc.stdin.write(json.dumps({"op": op, "batch": batch}) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"simulator host stopped during {op}")
        return json.loads(line)

    def arrays(self, blobs):
        raw = np.stack([np.frombuffer(base64.b64decode(b), np.uint8) for b in blobs])
        assert raw.shape[1] == self.size
        return {n: raw[:, o:o + k].copy().view(d).reshape(len(blobs), *s) for n, (d, s, o, k) in self.fields.items() if n in set(model_keys(9))}


class Nets:
    """the learner, and the old versions and fixed networks it meets (as many as fit are kept)"""
    def __init__(self, path, pool, device, keep=48):
        self.learner, self.pool, self.device, self.keep, self.old = load(path, device), Path(pool), device, keep, OrderedDict()
        self.snaps = sorted(self.pool.glob("*.pt"), key=lambda q: q.stat().st_mtime)
        self.frozen = sorted((self.pool / "frozen").glob("*.pt"))
        assert self.snaps and self.frozen and self.learner.own_tera_visible

    def draw(self, g):
        """the training's draw: half of the battles against itself; of the others 67% a fixed network, 8% a simple bot, 25% an old version (half of them one of the four newest)"""
        if g.random() < 0.5:
            return "self"
        r = g.random()
        if r < 0.67:
            return "frozen/" + self.frozen[g.integers(len(self.frozen))].name
        if r < 0.75:
            return "bot:" + ("heuristic", "max_power")[g.integers(2)]
        among = self.snaps[-4:] if g.random() < 0.5 else self.snaps
        return among[g.integers(len(among))].name

    def get(self, name):
        if name == "self":
            return self.learner
        if name not in self.old:
            while len(self.old) >= self.keep:
                self.old.popitem(last=False)
            self.old[name] = load(self.pool / name, self.device)
        self.old.move_to_end(name)
        return self.old[name]

    @torch.no_grad()
    def ask(self, name, host, blobs, seeds, chunk=512):
        """[(legal actions, their probabilities, value in -1 .. 1)]; seeds: the learner's id-dropout draws (0: none)"""
        net, arrays, out = self.get(name), host.arrays(blobs), []
        if not getattr(net, "own_tera_visible", False):
            arrays = v21_view(arrays)
        for c in range(0, len(blobs), chunk):
            part = {k: v[c:c + chunk] for k, v in arrays.items()} | {"drop_seed": np.asarray(seeds[c:c + chunk], np.int64)}
            y = net(batch_to_tensors(part, self.device), aux=False)
            for row, mask, value in zip(y["logits"].float().cpu().numpy().astype(np.float64), part["action_mask"], y["value"].float().cpu().numpy().reshape(-1), strict=True):
                legal = np.flatnonzero(mask)
                w = np.exp(row[legal] - row[legal].max())
                out.append((legal, w / w.sum(), float(value)))
        return out


def reward(winner, side):
    return 0.0 if winner not in ("p1", "p2") else 1.0 if winner == f"p{side + 1}" else -1.0


def play(host, nets, seed, first, count, stats, replay=8):
    """battles first .. first + count - 1 of the block, to their end, and the branches that start in them. Returns {battle: {side: [decision, ...]}} of the learner's sides"""
    made, new, draws, saved = {}, [], {}, 0
    for g in range(first, first + count):
        r = rng(seed, 0, g)
        made[g] = {"foe": nets.draw(r), "turns": {0: [], 1: []}, "open": {}}
        words = lambda: r.integers(0, 65536, size=4).tolist()  # noqa: E731
        new.append({"id": f"{g}", "seed": words(), "teamSeeds": [words(), words()]})
        draws[f"{g}"] = rng(seed, 1, g)
    branches, states = {}, host.call("new", new)
    while states:
        asks, live, drops = defaultdict(list), [], []
        for s in states:
            name = s["id"]
            branch = branches.get(name)
            if "error" in s:
                stats["errors"] += 1
                stats.setdefault("error", s["error"])
                if branch is None:
                    raise RuntimeError(f"battle {name}: {s['error']}")  # a real battle must not vanish: that would choose among battles
                branch["failed"] = True
                continue
            if branch is not None and branch["kind"] == "replay":  # the copy that repeats what was played must look exactly like the battle itself
                stats["replays"] += 1
                stats["replays_same"] += json.dumps({k: v for k, v in s.items() if k != "id"}, sort_keys=True) == branch["want"]
                if "terminal" not in s:
                    drops.append({"id": name})
                continue
            if "terminal" in s:
                if branch is not None:
                    branch["steps"].append((reward(s["winner"], branch["side"]), None))
                else:
                    b = made[int(name)]
                    for side, d in b["open"].items():
                        d["reward"] = reward(s["winner"], side)
                    b["open"] = {}
                    stats["cut"] += not s["terminal"]
                continue
            if branch is not None and len(branch["steps"]) == 1 and any(d["side"] == branch["side"] for d in s["decisions"]):
                live.append((s, "end"))  # the player's second decision: only its value is still needed
            else:
                live.append((s, "on"))
            for d in s["decisions"]:
                foe = made[int(name) if branch is None else branch["battle"]]["foe"]
                own = d["side"] == 0 or foe == "self"
                if live[-1][1] == "end" and d["side"] != branch["side"]:
                    continue
                asks["self" if own else foe].append((name, d["side"], d["obs"], int(draws[name].integers(1, 2 ** 31 - 1)) if own else 0))
        said = {}
        for who, rows in asks.items():
            if who.startswith("bot:"):
                for (name, side, _, _), a in zip(rows, host.call("bot", [{"id": n, "side": k, "name": who[4:]} for n, k, *_ in rows]), strict=True):
                    said[name, side] = ("bot", a["action"])
            else:
                for (name, side, blob, ds), e in zip(rows, nets.ask(who, host, [x[2] for x in rows], [x[3] for x in rows]), strict=True):
                    said[name, side] = (*e, blob, ds)
        step, saves, twins = [], [], []
        for s, what in live:
            name = s["id"]
            branch = branches.get(name)
            if what == "end":
                branch["steps"].append((0.0, said[name, branch["side"]][2]))
                drops.append({"id": name})
                continue
            acts = {}
            for d in s["decisions"]:
                e, k = said[name, d["side"]], d["side"]
                if isinstance(e[0], str):  # a simple bot
                    mask = host.arrays([d["obs"]])["action_mask"][0]
                    acts[k] = e[1] if e[1] >= 0 else int(draws[name].choice(np.flatnonzero(mask)))
                    continue
                legal, pi, value = e[:3]
                acts[k] = int(draws[name].choice(legal, p=pi))
                if branch is not None and k == branch["side"]:
                    branch["steps"].append((0.0, value))
            if branch is None:
                b, picked = made[int(name)], []
                for d in s["decisions"]:
                    k = d["side"]
                    if not (k == 0 or b["foe"] == "self"):
                        continue
                    legal, pi, value, blob, ds = said[name, k]
                    f = int(pi.argmax())
                    t = {"obs": blob, "drop": ds, "action": acts[k], "value": value, "p": float(pi[f]), "favourite": int(legal[f]), "S": signal(pi, (value + 1) / 2), "other": -1, "branch": None, "reward": 0.0}
                    b["turns"][k].append(t)
                    b["open"][k] = t
                    if s["joint"] and len(legal) >= 2 and t["S"] >= CUT:
                        if acts[k] == t["favourite"]:
                            rest = np.delete(np.arange(len(legal)), f)
                            t["other"] = int(legal[draws[name].choice(rest, p=pi[rest] / pi[rest].sum())])
                        else:
                            t["other"] = t["favourite"]
                        picked.append((k, t))
                if picked:
                    root = f"{name}r{saved}"
                    saved += 1
                    saves.append({"id": name, "root": root})
                    for k, t in picked:
                        i = f"{root}s{k}"
                        t["branch"] = i
                        branches[i] = {"kind": "other", "battle": int(name), "side": k, "steps": [], "failed": False}
                        draws[i] = rng(seed, 2, int(name), len(b["turns"][k]), k)
                        twins.append({"id": i, "root": root, "choices": [{"side": x, "action": t["other"] if x == k else acts[x]} for x in sorted(acts)]})
                    if saved % replay == 0:
                        i = f"{root}same"
                        branches[i] = {"kind": "replay", "of": name}
                        twins.append({"id": i, "root": root, "choices": [{"side": x, "action": acts[x]} for x in sorted(acts)]})
            step.append({"id": name, "choices": [{"side": x, "action": acts[x]} for x in sorted(acts)]})
        host.call("drop", drops)
        for r in host.call("save", saves):
            if "error" in r:
                raise RuntimeError(f"save: {r['error']}")
        after = host.call("step", step)
        for s in after:
            for i in [x["id"] for x in twins if branches[x["id"]].get("of") == s["id"]]:
                branches[i]["want"] = json.dumps({k: v for k, v in s.items() if k != "id"}, sort_keys=True)
        states = after + host.call("twin", twins)
        host.call("forget", [{"id": x["root"], "root": x["root"]} for x in saves])
    for b in made.values():
        for side in b["turns"].values():
            for t in side:
                t["steps"] = None if t["branch"] is None or branches[t["branch"]]["failed"] else branches[t["branch"]]["steps"]
    stats["branches"] += sum(x["kind"] == "other" for x in branches.values())
    return made


def block(host, nets, seed, stats, battles=30):
    """the block's first NEED decisions, in the order of the battles, sides and turns, with both estimators' coefficients"""
    rows, first = [], 0
    while len(rows) < NEED:
        made = play(host, nets, seed, first, battles if first == 0 else 6, stats)
        for g in sorted(made):
            for side in (0, 1):
                turns = made[g]["turns"][side]
                if not turns:
                    continue
                whole, part = advantages([t["value"] for t in turns], [t["reward"] for t in turns])
                for t, a, d in zip(turns, whole, part):
                    t.update(whole=float(a), d_real=float(d), foe=made[g]["foe"], battle=g)
                    t["c_other"], t["c_real"], t["b"] = 0.0, float(a), t["action"]
                    if t["steps"]:
                        fav = t["action"] == t["favourite"]
                        t["d_other"] = two_steps(t["value"], t["steps"])
                        t["c_other"], t["c_real"] = coefficients(t["whole"], t["d_real"], t["d_other"], fav, t["p"])
                        t["b"] = t["other"] if fav else t["action"]
                    rows.append(t)
        first += len(made)
    stats["decisions"] += NEED
    stats["selected"] += sum(t["branch"] is not None for t in rows[:NEED])
    stats["without"] += sum(t["branch"] is not None and not t["steps"] for t in rows[:NEED])
    return rows[:NEED]


# ---------------------------------------------------------------- gradients

def gradients(net, host, rows, device, micro=128):
    """(ordinary, paired) mean policy gradients of the whole network, as flat vectors: before any clipping, advantages as they are, no other loss"""
    ps = [p for p in net.parameters() if p.requires_grad]
    out = [[torch.zeros_like(p) for p in ps] for _ in range(2)]
    for c in range(0, len(rows), micro):
        part = rows[c:c + micro]
        arrays = host.arrays([t["obs"] for t in part]) | {"drop_seed": np.asarray([t["drop"] for t in part], np.int64)}
        tens = batch_to_tensors(arrays, device)
        logp = torch.log_softmax(net(tens, aux=False)["logits"].float().masked_fill(tens["action_mask"] <= 0, float("-inf")), -1)
        col = lambda k: torch.tensor([t[k] for t in part], device=device)  # noqa: E731
        real, other = (logp.gather(1, col(k)[:, None]).squeeze(1) for k in ("action", "b"))
        losses = ((col("whole").float() * real).sum(), (col("c_other").float() * other + col("c_real").float() * real).sum())
        for i, loss in enumerate(losses):
            for acc, g in zip(out[i], torch.autograd.grad(loss / len(rows), ps, retain_graph=i == 0, allow_unused=True)):
                if g is not None:
                    acc += g
    return [torch.cat([x.reshape(-1) for x in o]) for o in out]


def sketch(v):
    """a short random projection that keeps inner products (for the check that both estimators mean the same)"""
    g = torch.Generator(device="cpu").manual_seed(9147999)
    where, sign = torch.randint(SKETCH, (len(v),), generator=g).to(v.device), (torch.randint(2, (len(v),), generator=g) * 2 - 1).to(v.device)
    return torch.zeros(SKETCH, dtype=torch.float64, device=v.device).index_add_(0, where, v.double() * sign).float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    a = ap.add_argument
    a("--net", type=Path, required=True), a("--pool", type=Path, required=True), a("--pair", type=int, nargs="+", required=True), a("--out", type=Path, required=True)
    a("--device", default="cuda"), a("--seed0", type=int, default=SEED0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    nets = Nets(a.net, a.pool, a.device)
    actor = load(a.net, a.device)
    with subprocess.Popen([os.environ.get("PORYGON_NODE", "node"), "--max-old-space-size=3000", str(Path(__file__).with_name("host.js"))], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        host = Host(proc)
        for k in a.pair:
            done = a.out / f"pair-{k:03d}.npz"
            if done.exists():
                continue
            stats, t0, g, rows = defaultdict(int), time.time(), [], []
            for seed in (a.seed0 + 2 * k, a.seed0 + 2 * k + 1):
                rows.append(block(host, nets, seed, stats))
                g.append(gradients(actor, host, rows[-1], a.device))
            stats["seconds"] = round(time.time() - t0, 1)
            dist = [float((g[0][m].double() - g[1][m].double()).square().sum()) for m in (0, 1)]
            assert np.isfinite(dist).all() and min(dist) > 0
            cols = {n: np.array([[t.get(n, np.nan) for t in r] for r in rows], np.float32) for n in ("whole", "d_real", "d_other", "c_other", "c_real", "p", "S", "value")}
            tmp = done.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, dist=dist, norms=[[float(x.double().square().sum()) for x in y] for y in g], sketch=np.stack([[sketch(x) for x in y] for y in g]), foes=np.array([[t["foe"] for t in r] for r in rows]),
                                stats=json.dumps(stats), net=str(a.net), **cols)
            tmp.rename(done)
            print(json.dumps({"pair": k, **stats}), flush=True)
        proc.stdin.close()


if __name__ == "__main__":
    main()
