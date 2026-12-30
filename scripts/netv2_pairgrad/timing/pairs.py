"""The training with paired advantages, as a real training would do it (PREREG.md, second number): the trainer porygon.v2.train as it is, with
- the simulator host that can play out the move not taken (host.js, copy.js),
- a collector that asks for these branches and sends their rows through the network together with the ordinary games' rows,
- the coefficients of the paired estimator beside the ordinary advantages, and a policy loss with the two clipped terms.
`on` switches it for one update at a time: with False every step is the ordinary training's own code.
Left out, both in favour of the pairs: branches against the two simple bots (4% of the battles), and the few decisions whose opponent does not choose in the same message."""
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import porygon.fastenv as fastenv
import porygon.fastenv_v2 as fv2
import porygon.v2.train as train
from porygon.fastenv import FastEnv
from porygon.v2.workers import ACT, DONE, LOGP, NEXT_V, OPP_C, OPP_T, VAL

CUT = 0.04
BRANCH, LAST, VOID = 32, 64, 128
ASK = 0x80000000
Base, base_build, base_losses = fv2.FastCollector, train.build_rollout, train.ppo_losses


class PairCollector(Base):
    on = False
    check = False  # tests: every branch repeats the real move, and its next row must be the battle's own next row

    def __init__(self, env, *a, **k):
        self.half = env.battles_per_worker
        self.asked = defaultdict(int)      # worker -> branches asked for since its process started
        self.branches = {}                 # (worker, k) -> what the branch has shown so far
        self.branch_rows = {}              # worker -> (batch, rows of branches) that wait for the network
        self.n_branches = self.n_void = 0
        super().__init__(env, *a, **k)

    # -- receiving: branch rows never reach the ordinary books
    def _poll(self, timeout):
        t0 = time.perf_counter()
        polled = self.env.poll(timeout)
        self.timing["poll_s"] += time.perf_counter() - t0
        for w, b in polled:
            self.in_flight.discard(w)
            mark = (b.flags & BRANCH) > 0
            if mark.any():
                t1 = time.perf_counter()
                self._branch_rows(w, b, np.flatnonzero(mark))
                b = b.take(~mark)
                self.timing["pair_s"] += time.perf_counter() - t1
            self._receive(b)
            if len(b):
                self.ready[w] = b
        for w, why in self.env.take_dead():
            for k in [k for k in self.branches if k[0] == w]:
                self.branches.pop(k)["void"] = True
            self.asked[w] = 0
            self.branch_rows.pop(w, None)
            self._restart(w, why)

    def _branch_rows(self, w, b, rows):
        keep = []
        local = b.slot[rows] - w * self.env.span
        for i, s in zip(rows, local):
            k = (w, int(s) // 2 - self.half)
            x = self.branches[k]
            if int(s) % 2 == x["side"]:
                x["r"].append(float(b.reward[i]))
                if b.flags[i] & fastenv.DONE:
                    x["void"] = bool(b.flags[i] & VOID)
                    self.n_void += x["void"]
                    x["v"].append(None)
                    del self.branches[k]
                    continue
            keep.append((int(i), k, int(s) % 2, bool(b.flags[i] & LAST)))
        if keep:
            self.branch_rows[w] = (b, keep)

    # -- acting: one pass of the networks for the ordinary rows and the branches' rows
    def _act(self, only_branches=False):
        if not self.on and not self.branch_rows:
            return super()._act()
        t_start = time.perf_counter()
        tm = self.timing
        ws = [] if only_branches else list(self.ready)
        batches = [self.ready.pop(w) for w in ws]
        extra, self.branch_rows = self.branch_rows, {}
        src = batches + [b for b, _ in extra.values()]                          # batches that hold rows for the networks
        all_rows = [np.flatnonzero(b.needs_action) for b in batches] + [np.array([i for i, *_ in keep]) for _, keep in extra.values()]
        info = [None] * len(batches) + [keep for _, keep in extra.values()]
        acts = [np.zeros(len(r), np.int64) for r in all_rows]
        by_name, rows = defaultdict(list), []
        for bi, (b, r) in enumerate(zip(src, all_rows)):
            mine = []
            for j, i in enumerate(r):
                if info[bi] is None:
                    s = int(b.slot[i])
                    if s % 2 == 1 and (s // 2) in self.dynbot:
                        acts[bi][j] = FastEnv.bot_action(self.dynbot[s // 2])
                        continue
                    name = self._opponent(s)
                else:
                    _, k, side, _ = info[bi][j]
                    name = self.branches[k]["foe"] if side == 1 else None
                if name is None:
                    mine.append(j)
                else:
                    by_name[name].append((bi, j))
            rows.append(np.asarray(mine, np.int64))
        t0 = time.perf_counter()
        if by_name:
            obs = [self._opp_obs(src, all_rows, items) for items in by_name.values()]
            t1 = time.perf_counter()
            if self.opp_fn_many is not None:
                got, counts = self.opp_fn_many(list(zip(by_name, obs)))
            else:
                got, counts = [self.opp_fn(name, ob) for name, ob in zip(by_name, obs)], {"opp_fwds": len(by_name)}
            tm["opp_fwd_s"] += time.perf_counter() - t1
            tm["opp_fwds"] += counts.get("opp_fwds", 1)
            tm["opp_fwd_nets"] += len(by_name)
            for key, v in counts.items():
                if key != "opp_fwds":
                    tm[key] += v
            for items, aa in zip(by_name.values(), got):
                self.opp_decisions += len(items)
                for (bi, j), a in zip(items, aa):
                    acts[bi][j] = int(a)
        tm["opp_s"] += time.perf_counter() - t0
        n = sum(map(len, rows))
        asks = defaultdict(list)                                                  # worker -> [(local slot, other action)]
        if n:
            raw = np.concatenate([self._pack(b, r[m]) for b, r, m in zip(src, all_rows, rows) if len(m)])
            batch = {k: raw[:, off:off + nb].copy().view(dtype).reshape(n, *shape) for k, (off, nb, shape, dtype) in self.packer.layout.items() if k in self.model_keys}
            seeds = self.rng.integers(1, 2 ** 62, n, dtype=np.int64) if self.id_dropout else np.zeros(n, np.int64)
            batch["drop_seed"] = seeds
            t1 = time.perf_counter()
            actions, logps, values, probs = self.act_fn(batch)
            tm["fwd_s"] += time.perf_counter() - t1
            tm["fwd_rows"] += n
            self.forward_batches += 1
            own = sum(len(m) for m, x in zip(rows, info) if x is None)            # the ordinary rows come first
            slots = np.concatenate([b.slot[r[m]] for b, r, m, x in zip(src, all_rows, rows, info) if x is None]) if own else np.zeros(0, np.int64)
            pos = {}
            for i, s in enumerate(map(int, slots)):
                prev = self.open.get(s)
                if prev is not None:
                    self._close(s, prev, float(values[i]), False)
                self.open[s] = [raw[i].tobytes(), int(actions[i]), float(logps[i]), float(values[i]), int(seeds[i]), 0.0, None, -1, 0.0, False]
                self.born[s] = self.rollout_index
                self.decisions[s] += 1
                pos[s] = i
            cls = batch["aux_opp_class"]
            for s, i in pos.items():
                j = pos.get(s ^ 1)
                if j is None:
                    continue
                c, p = cls[i], probs[j]
                ok = c >= 0
                if not ok.any():
                    continue
                target = np.zeros(fv2.N_OPP_CLASSES, np.float32)
                np.add.at(target, c[ok], p[ok])
                mass = target.sum()
                tr = self.open[s]
                tr[OPP_C] = int(c[int(actions[j])])
                if mass >= 0.5:
                    tr[OPP_T] = target / mass
            t2 = time.perf_counter()
            if self.on and own and not only_branches:
                self._ask(batches, all_rows, slots, pos, actions, logps, values, probs, asks)
            i = own
            for bi, m in enumerate(rows):                                         # the branches' own decisions: value first, action if it goes on
                if info[bi] is None:
                    continue
                for j in m:
                    _, k, side, last = info[bi][j]
                    x = self.branches[k]
                    if side == x["side"]:
                        x["v"].append(float(values[i]))
                        if last:
                            del self.branches[k]
                    acts[bi][j] = int(actions[i])
                    i += 1
            tm["pair_s"] += time.perf_counter() - t2
            i = 0
            for bi, m in enumerate(rows):
                if info[bi] is None:
                    acts[bi][m] = np.asarray(actions[i:i + len(m)])
                    i += len(m)
        # one message for each worker: the ordinary answers, the branches' answers, the new branches
        out = defaultdict(lambda: ([], []))
        for w, b, r, a in zip(ws, batches, all_rows, acts):
            out[w][0].append(b.slot[r] - w * self.env.span)
            out[w][1].append(a)
        for (w, (b, keep)), r, a in zip(extra.items(), all_rows[len(batches):], acts[len(batches):]):
            go = np.array([not last for *_, last in keep], bool)
            if go.any():
                out[w][0].append(b.slot[r][go] - w * self.env.span)
                out[w][1].append(a[go])
        for w, x in asks.items():
            out[w][0].append(np.array([s - ASK for s, _ in x], np.int64))          # the same 32 bits as s | ASK
            out[w][1].append(np.array([a for _, a in x], np.int64))
        for w, (ss, aa) in out.items():
            try:
                self.env._pending.pop(w, None)
                self.env.workers[w].send(np.concatenate(ss), np.concatenate(aa))
            except OSError as e:
                if not self.env.restart_dead:
                    raise
                self.env.dead.append((w, repr(e)))
                continue
            self.in_flight.add(w)
        tm["act_s"] += time.perf_counter() - t_start
        tm["acts"] += 1
        tm["act_workers"] += len(ws)

    def _ask(self, batches, all_rows, slots, pos, actions, logps, values, probs, asks):
        """Branches where both sides choose now and S is at least CUT"""
        n = len(slots)
        win = (values[:n] + 1) / 2
        want = (1 - (probs[:n] ** 2).sum(1)) * win * (1 - win) >= CUT
        both = set()
        for b, r in zip(batches, all_rows):
            both.update(map(int, b.slot[r]))
        for i in np.flatnonzero(want):
            s = int(slots[i])
            if (s ^ 1) not in both or (s // 2) in self.dynbot:
                continue
            p, a = probs[i].astype(np.float64), int(actions[i])
            f = int(p.argmax())
            alt = f
            if a == f:
                rest = p.copy()
                rest[f] = 0.0
                rest /= rest.sum()
                alt = int(self.rng.choice(len(rest), p=rest))
            if self.check:
                alt = a
            w = s // self.env.span
            k = (w, self.asked[w])
            self.asked[w] += 1
            x = {"side": s % 2, "foe": self._opponent(s ^ 1) if s % 2 == 0 else None, "r": [], "v": [], "b": alt if a == f else a,
                 "logp": float(np.log(max(p[alt if a == f else a], 1e-30))), "favourite": a == f, "p": float(p[f]), "void": False}
            self.branches[k] = x
            self.open[s].append(x)
            asks[w].append((s - w * self.env.span, alt))
            self.n_branches += 1

    def step(self, timeout=1.0):
        if self.ready or self.branch_rows:
            self._act()
        self._poll(timeout)

    # -- the end of a rollout: every branch is played to its end before the ordinary bootstrap
    def drain(self):
        while self.in_flight or self.branch_rows:
            if not self.in_flight:
                self._act(only_branches=True)
            self._poll(1.0)
        assert not self.branches, f"{len(self.branches)} branches without an end"
        super().drain()

    def take(self):
        self.timing["pair_branches"], self.timing["pair_void"] = self.n_branches, self.n_void
        self.n_branches = self.n_void = 0
        return super().take()


def build_rollout(segments, packer, gamma, lam):
    """The ordinary arrays; if the rollout has branches, also pair_b, pair_logp, pair_c (coefficient of the other move) and pair_real (of the real one), scaled as the ordinary advantages are"""
    data = base_build(segments, packer, gamma, lam)
    rows = [t for seg in segments.values() for t in seg]
    if not any(len(t) > 10 for t in rows):
        return data
    n, u = len(rows), gamma * lam
    adv = data["adv"]
    b, logp, c, real = data["action"].copy(), data["logp"].copy(), np.zeros(n, np.float32), adv.copy()
    delta = np.array([data["reward"][i] + (0.0 if t[DONE] else gamma * t[NEXT_V]) - t[VAL] for i, t in enumerate(rows)])
    i = 0
    for seg in segments.values():
        for j, t in enumerate(seg):
            x = t[10] if len(t) > 10 else None
            if x is not None and not x["void"] and x["v"]:
                more = j + 1 < len(seg) or t[DONE]                                # a rollout's last decision has one step only: so has its branch
                d_real = delta[i] + (u * delta[i + 1] if j + 1 < len(seg) and not t[DONE] else 0.0)
                v0, d_other, w = t[VAL], 0.0, 1.0
                for r, v in list(zip(x["r"], x["v"]))[:2 if more else 1]:
                    d_other += w * (r + (0.0 if v is None else gamma * v) - v0)
                    v0, w = v, w * u
                d_b, d_f = (d_other, d_real) if x["favourite"] else (d_real, d_other)
                b[i], logp[i], c[i], real[i] = x["b"], x["logp"], (1 - x["p"]) * (d_b - d_f), adv[i] - d_real
            i += 1
    mean, sd = adv.mean(), adv.std() + 1e-8
    data |= {"pair_b": b, "pair_logp": logp, "pair_c": (c / sd).astype(np.float32), "pair_real": ((real - mean) / sd).astype(np.float32)}
    return data


def ppo_losses(out, mb, args, normalized=False):
    L = base_losses(out, mb, args, normalized)
    if "pair_c" not in mb:
        return L
    logp_all = torch.log_softmax(out["logits"].float(), -1)
    total = 0.0
    for a, old, coef in ((mb["action"], mb["logp"], mb["pair_real"]), (mb["pair_b"], mb["pair_logp"], mb["pair_c"])):
        ratio = (logp_all.gather(1, a.long()[:, None]).squeeze(1) - old).clamp(max=train.LOG_RATIO_CAP).exp()
        total = total - torch.min(ratio * coef, ratio.clamp(1 - args.clip_range, 1 + args.clip_range) * coef).mean()
    return L | {"pg": total}


def install():
    fastenv.JS = Path(__file__).parent
    fv2.FastCollector, train.build_rollout, train.ppo_losses = PairCollector, build_rollout, ppo_losses
