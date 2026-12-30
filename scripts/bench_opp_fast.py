"""--opp-fast on a graphics card: the pool opponents' share of a collector step, replayed as the main training has it.

    python scripts/bench_opp_fast.py POOL_DIR [--check] [--blocks 2] [--steps 60] [--warmup 40]

POOL_DIR: snapshots (*.pt) and frozen/*.pt, ideally on a local disk. The main training's own numbers (2026-12-30): 28
workers x 16 pool battles, 67% of them against one of 14 frozen nets, 8% against bots, the rest half against the 4
newest snapshots and half against any of ~2,440; 68% of the battles need the opponent's action in a step; a battle
lasts ~58 steps. Files are drawn with that rule; fewer files than --names stand for several names each, so that a name
is as rarely in the cache as there. Observations are synthetic.

Every variant (none, load, load+slots, all) replays the same draws; blocks in the order A B C D D C B A, each a new
trainer that first plays --warmup steps. Printed per variant: ms per step, of which loading, fills and padded rows
per step; and what that means for a 25.4 s update of 48.4 steps. --check: instead, the logits of every variant against
'none' on 25 steps without TF32 (at most 5e-5 on legal actions, the same nets, loads and rows)."""

import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import torch

from porygon.v2.model import load
from porygon.v2.synthetic import synthetic_obs
from porygon.v2.train import PoolLoads, Trainer, parse_args

VARIANTS = ("", "load", "load,slots", "all")


class Names(type(Path())):
    """The pool directory under --names many names: snapshot 's0007.pt' is file 7 mod the number of files."""
    files: list = []

    def __truediv__(self, name):
        name = str(name)
        return self.files[int(name[1:5]) % len(self.files)] if name[:1] == "s" and name[1:5].isdigit() else Path(self).joinpath(name)


def draws(a, frozen: list[str], seed: int):
    """Per step the [(name, rows)] of the opponents that act, in the collector's order (first seen first)."""
    rng = np.random.default_rng(seed)
    n = a.workers * a.pool_battles

    def new():
        r = rng.random()
        if r < 0.67:
            return frozen[rng.integers(len(frozen))]
        if r < 0.75:
            return None  # a bot
        return f"s{(a.names - 1 - rng.integers(4)) if rng.random() < 0.5 else rng.integers(a.names):04d}.pt"
    opp = [new() for _ in range(n)]
    while True:
        step = {}
        for b in range(n):
            if rng.random() < 1 / 58:
                opp[b] = new()
            if opp[b] is not None and rng.random() < 0.68:
                step[opp[b]] = step.get(opp[b], 0) + 1
        yield list(step.items())


def trainer(a, dev, actor, fast: str) -> Trainer:
    t = object.__new__(Trainer)
    t.args = parse_args(["--format", "gen9randombattle", "--snapshot-cache", "192", "--stacked-opp", "--opp-fast", fast])
    t.gen, t.device, t.compile, t.amp, t.pool_loads = 9, dev, dev.type == "cuda" and not a.no_compile, False, PoolLoads()
    t.pool_dir, t.snapshots, t.actor = Names(a.pool), {}, actor
    return t


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pool", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--warmup", type=int, default=40)
    p.add_argument("--blocks", type=int, default=2)
    p.add_argument("--names", type=int, default=2440)
    p.add_argument("--workers", type=int, default=28)
    p.add_argument("--pool-battles", type=int, default=16)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-compile", action="store_true")
    a = p.parse_args(argv)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest" if a.check else "high")
    dev = torch.device(a.device)
    Names.files = sorted(a.pool.glob("*.pt"))
    frozen = sorted(f"frozen/{f.name}" for f in (a.pool / "frozen").glob("*.pt"))
    actor = load(Names.files[-1], dev)
    if dev.type == "cuda" and not a.no_compile:
        actor.compile_damage()
    rng = np.random.default_rng(0)
    bank = synthetic_obs(9, 512, 8, rng)
    bank |= {"tera_v21": np.zeros_like(bank["tera"]), "tera_p_v21": bank["tera_p"]}
    print(f"{dev} {torch.cuda.get_device_name(dev) if dev.type == 'cuda' else ''} torch {torch.__version__}, "
          f"{len(Names.files)} files as {a.names} names, {len(frozen)} frozen", flush=True)

    def items(step):
        at, out = 0, []
        for name, n in step:
            idx = np.arange(at, at + n) % 512
            out.append((name, {k: v[idx] for k, v in bank.items()}))
            at += n
        return out

    def play(t, steps, gen, rows=None):
        sums = {}
        for _ in range(steps):
            it = items(next(gen))
            _, st = t._opp_act_many(it)
            assert "opp_stack_errors" not in st and not st["opp_uniform"], (st, t.pool_loads.take())
            for k, v in st.items():
                sums[k] = sums.get(k, 0) + v
        return sums

    if a.check:
        out = {}
        for fast in VARIANTS:
            t, got = trainer(a, dev, actor, fast), []
            t._opp_sample = lambda lg, b, got=got: (got.append((lg, b["action_mask"])), np.zeros(len(b["action_mask"])))[1]
            play(t, 25, draws(a, frozen, 1))
            out[fast] = got, list(t.snapshots), t.pool_loads.take()
            ref = out[""]
            assert out[fast][1:] == ref[1:] and len(got) == len(ref[0])
            worst = 0.0
            for (x, m), (y, m2) in zip(ref[0], got):
                legal = torch.from_numpy(m) > 0
                assert np.array_equal(m, m2) and torch.equal(x[~legal], y[~legal])
                assert torch.isfinite(x[legal]).all() and torch.isfinite(y[legal]).all()
                worst = max(worst, float((x - y)[legal].abs().max()) if legal.any() else 0.0)
            print(f"check {fast or 'none':12s} {len(got)} nets, largest difference {worst:.2e}", flush=True)
            assert worst <= 5e-5
            del t
            gc.collect()
            torch.cuda.empty_cache() if dev.type == "cuda" else None
        print("CHECK PASSED")
        return

    order = [v for b in range(a.blocks) for v in (VARIANTS if b % 2 == 0 else VARIANTS[::-1])]
    ms = {v: [] for v in VARIANTS}
    for i, fast in enumerate(order):
        t, gen = trainer(a, dev, actor, fast), draws(a, frozen, 10 + i // len(VARIANTS))
        play(t, a.warmup, gen)
        t0 = time.perf_counter()
        st = play(t, a.steps, gen)
        x = (time.perf_counter() - t0) * 1e3 / a.steps
        ms[fast].append(x)
        per = {k: v / a.steps for k, v in st.items()}
        mem = torch.cuda.max_memory_reserved() / 2 ** 30 if dev.type == "cuda" else 0
        print(f"{fast or 'none':12s} {x:7.1f} ms a step: loading {1e3 * per['opp_load_s']:.1f}, {per['opp_stack_refills']:.1f} fills, "
              f"{per['opp_fwds']:.2f} forwards, rows {per['opp_rows']:.0f} padded {per['opp_rows_padded']:.0f}, {mem:.1f} GiB"
              + (f", quick loads {t.pool_fast.fast} of {t.pool_fast.fast + t.pool_fast.slow}" if "pool_fast" in t.__dict__ else ""), flush=True)
        del t
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
    base = np.mean(ms[""])
    for v in VARIANTS:
        m = np.mean(ms[v])
        print(f"RESULT {v or 'none':12s} {m:7.1f} ms, blocks {[round(x, 1) for x in ms[v]]}; {base / m:.2f}x; on the measured update "
              f"(7.8 s of 25.4 s are these calls) {25.4 / (25.4 - 7.8 * (1 - m / base)):.3f}x")


if __name__ == "__main__":
    sys.exit(main())
