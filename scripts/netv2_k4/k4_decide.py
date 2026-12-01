"""K4 Stage 0 decision. Pure. See K4-STAGE0-PREREG.md.

No checkpoint, no environment, and no training. The runner passes arrays.
"""
from __future__ import annotations

import math
import zlib

import numpy as np

SEED = 8281601
TRAIN_ROWS = 2_000_000
TRAIN_BATTLES_MIN = 2000
TEST_BATTLES_MIN = 2000
TOTAL_ROW_CAP = 6_000_000
ERROR_SHARE = 0.01
EMPTY_SHARE = 0.05
WORKERS = 4
BATTLES = 1
EPOCHS = 3
BATCH = 4096
LR = 7e-5
GAMMA = 0.9999
LAM = 0.754
N_ROLLOUTS = 8
ROLLOUT_N = 40960
GRAD_BATCH = 4096
GRAD_EPOCHS = 3
GRAD_SEED0 = 8281701
PROJ_DIM = 4096
BOOT_REPS = 10_000
BOOT_MSE = 8281602
BOOT_COH = 8281604
COH_LEVEL = 0.010
COH_LIFT = 0.005
MSE_DROP = 0.20
EMBED = 16
Z_MONS = 6
Z_FIELDS = 8
SLACK = 1e-12
MSE_FLOOR = 1e-12
CKPT_MD5 = "55940b3f79245514c8444bf57972487c"
TEMPERATURE = 1.0
D_MODEL = 256
VALUE_HIDDEN = 256


def game_id(seed: int, worker: int, k: int) -> str:
    """One battle per worker. The host id is `<worker seed>:0:<k>`."""
    if min(int(worker), int(k)) < 0:
        raise ValueError("game id")
    return f"{int(seed) * 1000 + int(worker)}:0:{int(k)}"


def is_test_game(gid: str) -> bool:
    if not isinstance(gid, str) or not gid:
        raise ValueError("game id")
    return (zlib.crc32(gid.encode("utf-8")) & 0xFFFFFFFF) % 5 == 0


def gae(reward, value, done, gamma: float = GAMMA, lam: float = LAM) -> np.ndarray:
    """One finished segment, time order. The last row is terminal, so its bootstrap is zero.

    `reward[t]` is everything from after action t until the next decision, including the
    terminal reward on the last row. This is the collector's sum, not a second copy of it.
    """
    r = np.asarray(reward, dtype=np.float64)
    v = np.asarray(value, dtype=np.float64)
    d = np.asarray(done, dtype=np.float64)
    if r.ndim != 1 or r.shape != v.shape or r.shape != d.shape or len(r) == 0:
        raise ValueError("gae shape")
    if d[-1] != 1.0:
        raise ValueError("segment does not end")
    nxt = np.zeros(len(r), dtype=np.float64)
    if len(r) > 1:
        nxt[:-1] = v[1:]
    delta = r + float(gamma) * nxt * (1.0 - d) - v
    adv = np.zeros(len(r), dtype=np.float64)
    g = 0.0
    for t in range(len(r) - 1, -1, -1):
        cont = 0.0 if t == len(r) - 1 else (1.0 - d[t])
        g = float(delta[t] + float(gamma) * float(lam) * cont * g)
        adv[t] = g
    return adv


class SeatLedger:
    """Where a fastenv row's reward goes. Matches FastCollector: the row's reward is added to the
    previous open decision, a new decision starts at reward 0, and a terminal row closes it.
    """

    def __init__(self):
        self.open: dict[int, list[int]] = {}
        self.reward: list[float] = []
        self.done: list[float] = []
        self.closed: list[list[int]] = []

    def row(self, slot: int, reward: float, decision: bool, done: bool) -> int | None:
        slot = int(slot)
        if slot in self.open:
            self.reward[self.open[slot][-1]] += float(reward)
        if done:
            if slot in self.open:
                sl = self.open.pop(slot)
                self.done[sl[-1]] = 1.0
                self.closed.append(list(sl))
            return None
        if not decision:
            return None
        i = len(self.reward)
        self.reward.append(0.0)
        self.done.append(0.0)
        self.open.setdefault(slot, []).append(i)
        return i


def match_rms(adv_pub, adv_priv) -> np.ndarray:
    """Scale the privileged advantages onto the public running RMS, one finished segment.

    Step t uses advantages 0..t only. The public advantages are not rescaled.
    """
    a = np.asarray(adv_pub, dtype=np.float64)
    b = np.asarray(adv_priv, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError("rms shape")
    out = np.empty(len(a), dtype=np.float64)
    s_pub = 0.0
    s_priv = 0.0
    for t in range(len(a)):
        s_pub += float(a[t]) * float(a[t])
        s_priv += float(b[t]) * float(b[t])
        n = t + 1
        scale = math.sqrt(s_pub / n) / max(math.sqrt(s_priv / n), 1e-8)
        out[t] = float(b[t]) * scale
    return out


def fwht(a: np.ndarray) -> np.ndarray:
    """Unnormalized Walsh-Hadamard transform. The length must be a power of two.

    Same transform as the K2 probe: pad, Rademacher diagonal, then this, then seeded coordinates.
    """
    a = np.array(a, dtype=np.float64, copy=True)
    n = a.shape[0]
    if n == 0 or n & (n - 1):
        raise ValueError(f"length {n} is not a power of two")
    h = 1
    while h < n:
        a = a.reshape(-1, 2, h)
        x = a[:, 0, :].copy()
        y = a[:, 1, :]
        a[:, 0, :] = x + y
        a[:, 1, :] = x - y
        a = a.reshape(n)
        h *= 2
    return a


class SRHT:
    def __init__(self, n_params: int, dim: int, seed: int):
        if n_params < 1 or dim < 1:
            raise ValueError((n_params, dim))
        self.n_params = int(n_params)
        self.n = 1 << (self.n_params - 1).bit_length()
        if dim > self.n:
            raise ValueError(f"dim {dim} exceeds padded length {self.n}")
        self.dim = int(dim)
        rng = np.random.Generator(np.random.PCG64(seed))
        self.signs = rng.integers(0, 2, size=self.n, dtype=np.int8) * np.int8(2) - np.int8(1)
        self.idx = np.sort(rng.choice(self.n, size=self.dim, replace=False))
        self.scale = 1.0 / math.sqrt(self.dim)

    def apply(self, g: np.ndarray) -> np.ndarray:
        if g.shape != (self.n_params,):
            raise ValueError(f"gradient length {g.shape} != {self.n_params}")
        x = np.zeros(self.n, np.float64)
        x[: self.n_params] = g
        x *= self.signs
        return fwht(x)[self.idx] * self.scale


def percentile_type7(x, q: float) -> float:
    """Hyndman-Fan type 7, the same ends as numpy.percentile."""
    v = np.sort(np.asarray(x, dtype=np.float64))
    if len(v) == 0:
        raise ValueError("empty percentile")
    if len(v) == 1:
        return float(v[0])
    pos = (len(v) - 1) * float(q)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    w = pos - lo
    return float(v[lo] * (1.0 - w) + v[hi] * w)


def relative_mse(batch_grads, ref) -> float:
    """Median over batches of ||g - ref||^2 / ||ref||^2."""
    g = np.asarray(batch_grads, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    if g.ndim != 2 or r.shape != (g.shape[1],) or len(g) == 0:
        raise ValueError("mse shape")
    denom = float(r @ r)
    if not math.isfinite(denom) or denom <= 0.0:
        raise ValueError("reference norm")
    diff = g - r
    per = np.sum(diff * diff, axis=1) / denom
    if not np.isfinite(per).all():
        raise ValueError("non-finite mse")
    return float(np.median(per))


def rollout_reference(full_grads, index: int) -> np.ndarray:
    """Mean of the other rollouts' full gradients. A rollout is not its own reference."""
    g = np.asarray(full_grads, dtype=np.float64)
    if g.ndim != 2 or not 0 <= int(index) < len(g) or len(g) < 2:
        raise ValueError("reference")
    keep = np.ones(len(g), dtype=bool)
    keep[int(index)] = False
    return g[keep].mean(axis=0)


def coherence(grads, rollout_ids) -> float:
    """|E g|^2 / E|g|^2. The numerator uses only pairs from different rollouts."""
    g = np.asarray(grads, dtype=np.float64)
    rid = np.asarray(rollout_ids, dtype=np.int64)
    if g.ndim != 2 or rid.shape != (len(g),) or len(g) < 2:
        raise ValueError("coherence shape")
    if not np.isfinite(g).all():
        raise ValueError("non-finite gradient")
    energy = float(np.mean(np.sum(g * g, axis=1)))
    total = g.sum(axis=0)
    num = float(total @ total)
    den = float(len(g) * len(g))
    for r in np.unique(rid):
        block = g[rid == r]
        s = block.sum(axis=0)
        num -= float(s @ s)
        den -= float(len(block) * len(block))
    if den <= 0.0 or energy <= 0.0:
        raise ValueError("coherence undefined")
    return (num / den) / energy


def _mean_reduction(mse_pub, mse_priv) -> float:
    p = np.asarray(mse_pub, dtype=np.float64)
    v = np.asarray(mse_priv, dtype=np.float64)
    if p.shape != v.shape or len(p) == 0 or np.any(p <= MSE_FLOOR):
        raise ValueError("mse reduction")
    return float(np.mean((p - v) / p))


def _boot_means(values, reps: int, seed: int) -> tuple[float, float]:
    x = np.asarray(values, dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    n = len(x)
    stats = np.empty(int(reps), dtype=np.float64)
    for i in range(int(reps)):
        stats[i] = float(x[rng.integers(0, n, size=n)].mean())
    return percentile_type7(stats, 0.025), percentile_type7(stats, 0.975)


def _boot_coherence(pub, priv, ids, reps: int, seed: int) -> tuple[float, float]:
    rid = np.asarray(ids, dtype=np.int64)
    rolls = np.unique(rid)
    if len(rolls) < 2:
        raise ValueError("coherence bootstrap")
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    stats = np.empty(int(reps), dtype=np.float64)
    blocks = {int(r): (rid == r) for r in rolls}
    for i in range(int(reps)):
        draw = rolls[rng.integers(0, len(rolls), size=len(rolls))]
        gp, gv, ii = [], [], []
        for new_id, r in enumerate(draw):
            m = blocks[int(r)]
            gp.append(pub[m])
            gv.append(priv[m])
            ii.append(np.full(int(m.sum()), new_id, dtype=np.int64))
        ids_b = np.concatenate(ii)
        stats[i] = coherence(np.concatenate(gv), ids_b) - coherence(np.concatenate(gp), ids_b)
    return percentile_type7(stats, 0.025), percentile_type7(stats, 0.975)


def audit_split(train_ids, test_ids) -> str | None:
    train, test = list(train_ids), list(test_ids)
    if len(train) != len(set(train)) or len(test) != len(set(test)):
        return "duplicate battle id"
    if set(train) & set(test):
        return "battle in both splits"
    for gid in train:
        if is_test_game(gid):
            return f"test id in the train file {gid}"
    for gid in test:
        if not is_test_game(gid):
            return f"train id in the test file {gid}"
    return None


def official_config(got: dict) -> str | None:
    expect = {
        "seed": SEED,
        "train_rows": TRAIN_ROWS,
        "epochs": EPOCHS,
        "batch": BATCH,
        "workers": WORKERS,
        "battles": BATTLES,
        "lr": LR,
        "rollouts": N_ROLLOUTS,
        "rollout_n": ROLLOUT_N,
    }
    for key, val in expect.items():
        if key not in got or got[key] != val:
            return f"{key} is {got.get(key)!r}, pre-registered {val!r}"
    return None


def closing_line(decision: str) -> str:
    if decision == "GO":
        return "Stage 1 is authorised by this result."
    return "This result does not authorise Stage 1."


def verdict(sample: dict) -> dict:
    """GO, KILL, or FAILED. FAILED means the harness did not measure the question."""
    failed = []
    try:
        n_train = int(sample["n_train"])
        n_train_battles = int(sample["n_train_battles"])
        n_test_battles = int(sample["n_test_battles"])
        n_games = int(sample["n_games"])
        n_errors = int(sample["n_errors"])
        n_empty = int(sample["n_empty"])
        n_roll = int(sample["n_rollouts"])
        leakage_ok = bool(sample["leakage_ok"])
    except (KeyError, TypeError, ValueError) as e:
        return {"decision": "FAILED", "reasons": [f"missing count {e}"], "summary": ""}
    if n_train < TRAIN_ROWS:
        failed.append(f"train rows {n_train}, need {TRAIN_ROWS}")
    if n_train_battles < TRAIN_BATTLES_MIN:
        failed.append(f"train battles {n_train_battles}, need {TRAIN_BATTLES_MIN}")
    if n_test_battles < TEST_BATTLES_MIN:
        failed.append(f"test battles {n_test_battles}, need {TEST_BATTLES_MIN}")
    if n_games <= 0 or n_errors > n_games or n_errors / n_games > ERROR_SHARE + SLACK:
        failed.append(f"errors {n_errors}/{n_games}")
    closed = n_games + n_empty
    if n_empty < 0 or closed <= 0 or n_empty / closed > EMPTY_SHARE + SLACK:
        failed.append(f"empty games {n_empty}/{closed}")
    if n_roll != N_ROLLOUTS:
        failed.append(f"rollouts {n_roll}, need {N_ROLLOUTS}")
    if not leakage_ok:
        failed.append("privileged input reached the actor gradient")
    if failed:
        return {"decision": "FAILED", "reasons": failed, "summary": ""}
    try:
        mse_pub = np.asarray(sample["mse_pub"], dtype=np.float64)
        mse_priv = np.asarray(sample["mse_priv"], dtype=np.float64)
        pub = np.asarray(sample["grads_pub"], dtype=np.float64)
        priv = np.asarray(sample["grads_priv"], dtype=np.float64)
        ids = np.asarray(sample["rollout_ids"], dtype=np.int64)
        if mse_pub.shape != (N_ROLLOUTS,) or mse_priv.shape != (N_ROLLOUTS,):
            raise ValueError("mse length")
        if pub.shape != priv.shape or pub.ndim != 2 or ids.shape != (len(pub),):
            raise ValueError("gradient shape")
        if len(np.unique(ids)) != N_ROLLOUTS:
            raise ValueError("rollout ids")
        if np.any(mse_pub <= MSE_FLOOR) or not np.isfinite(mse_pub).all() or not np.isfinite(mse_priv).all():
            raise ValueError("mse floor")
        red = (mse_pub - mse_priv) / mse_pub
        reduction = float(red.mean())
        red_lo, red_hi = _boot_means(red, BOOT_REPS, BOOT_MSE)
        coh_pub = coherence(pub, ids)
        coh_priv = coherence(priv, ids)
        lift = coh_priv - coh_pub
        lift_lo, lift_hi = _boot_coherence(pub, priv, ids, BOOT_REPS, BOOT_COH)
    except (KeyError, TypeError, ValueError) as e:
        return {"decision": "FAILED", "reasons": [f"gradient sample {e}"], "summary": ""}
    reasons = []
    if not reduction >= MSE_DROP - SLACK:
        reasons.append(f"mse reduction {reduction:.6f} is below {MSE_DROP}")
    if not red_lo > 0.0:
        reasons.append(f"mse reduction lower CI {red_lo:.6f} is not above 0")
    if not coh_priv >= COH_LEVEL - SLACK:
        reasons.append(f"privileged coherence {coh_priv:.6f} is below {COH_LEVEL}")
    if not lift >= COH_LIFT - SLACK:
        reasons.append(f"coherence lift {lift:.6f} is below {COH_LIFT}")
    if not lift_lo > 0.0:
        reasons.append(f"coherence lift lower CI {lift_lo:.6f} is not above 0")
    decision = "KILL" if reasons else "GO"
    summary = (
        f"mse reduction {reduction:.4f} (95% CI {red_lo:.4f} to {red_hi:.4f}); "
        f"coherence public {coh_pub:.4f}, privileged {coh_priv:.4f}, "
        f"lift {lift:.4f} (95% CI {lift_lo:.4f} to {lift_hi:.4f})"
    )
    return {
        "decision": decision,
        "reasons": reasons,
        "summary": summary,
        "mse_reduction": reduction,
        "mse_lo": red_lo,
        "mse_hi": red_hi,
        "coh_pub": coh_pub,
        "coh_priv": coh_priv,
        "coh_lift": lift,
        "coh_lo": lift_lo,
        "coh_hi": lift_hi,
    }
