"""K3 Stage 0 decision rules. Pure. See K3-STAGE0-PREREG.md.

No checkpoint, no environment, and no training. The runner passes arrays.
"""
from __future__ import annotations

import math
import zlib

import numpy as np

SEED = 8281401
TRAIN_ROWS = 2_000_000
TRAIN_BATTLES_MIN = 2000
TEST_BATTLES_MIN = 2000
TOTAL_ROW_CAP = 6_000_000
RANK_ATTEMPTS = 1000
RANK_SEED0 = 8281500
RANK_SCORED_MIN = 200
RANK_DECISIVE_MIN = 200
HARNESS_SKIP_SHARE = 0.20
ERROR_SHARE = 0.01
EMPTY_SHARE = 0.05
REL_BAR = 0.02
SLACK = 1e-12
SCORE_TIE = 1e-6
MEAN_BRIER_FLOOR = 1e-8
BOOT_REPS = 10_000
BOOT_SEED = 8281402
RANK_BOOT_SEED = 8281404
BATCH = 4096
EPOCHS = 3
LR = 7e-5
WEIGHT_DECAY = 0.01
GRAD_CLIP = 0.5
ADAM_B1 = 0.9
ADAM_B2 = 0.999
ADAM_EPS = 1e-8
WORKERS = 4
BATTLES = 32
CHUNK = 128
TURN_AT = 8
TEMPERATURE = 1.0
D_MODEL = 256
VALUE_HIDDEN = 256
QUERY_STD = 0.02
STEP_CAP = 1500
CKPT_MD5 = "55940b3f79245514c8444bf57972487c"


def game_id(seed: int, worker: int, battle: int, k: int) -> str:
    """The fastenv id `<worker seed>:<battle position>:<k>`. Both seats share it."""
    if min(int(worker), int(battle), int(k)) < 0:
        raise ValueError("game id")
    return f"{int(seed) * 1000 + int(worker)}:{int(battle)}:{int(k)}"


def is_test_game(gid: str) -> bool:
    """About one fifth of ids. The same id always takes the same side of the split."""
    if not isinstance(gid, str) or not gid:
        raise ValueError("game id")
    return (zlib.crc32(gid.encode("utf-8")) & 0xFFFFFFFF) % 5 == 0


class Splitter:
    """Assigns the host's game index. `host.js` `emitSlot` writes side 0's terminal row, then side
    1's, then starts the next battle and writes its decision rows. The battle index advances on
    side 0's terminal row. Side 1 keeps the index it was given when its first decision arrived.
    """

    def __init__(self, seed: int, span: int):
        if int(span) <= 0 or int(span) % 2 != 0:
            raise ValueError("span")
        self.seed = int(seed)
        self.span = int(span)
        self._k: dict[tuple[int, int], int] = {}
        self._active: dict[int, int] = {}

    def _parts(self, slot: int) -> tuple[int, int, int]:
        if int(slot) < 0:
            raise ValueError("slot")
        local = int(slot) % self.span
        return int(slot) // self.span, local // 2, local % 2

    def on_decision(self, slot: int) -> str:
        worker, battle, _side = self._parts(slot)
        if int(slot) not in self._active:
            self._active[int(slot)] = self._k.get((worker, battle), 0)
        return game_id(self.seed, worker, battle, self._active[int(slot)])

    def on_done(self, slot: int) -> str | None:
        worker, battle, side = self._parts(slot)
        gid = None
        if int(slot) in self._active:
            gid = game_id(self.seed, worker, battle, self._active.pop(int(slot)))
        if side == 0:
            key = (worker, battle)
            self._k[key] = self._k.get(key, 0) + 1
        return gid


def keep_row(present, fainted) -> list[bool]:
    """Twelve flags. Drop a fainted mon and an empty slot on our side. Keep an unseen opponent."""
    if len(present) != 12 or len(fainted) != 12:
        raise ValueError("12 mons")
    out = []
    for i in range(12):
        here = float(present[i]) > 0.0
        gone = float(fainted[i]) > 0.0
        out.append(not ((here and gone) or (i < 6 and not here)))
    return out


def sigmoid(z: float) -> float:
    z = float(z)
    if not math.isfinite(z):
        raise ValueError("non-finite logit")
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def probabilities(logits) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim != 1:
        raise ValueError("logits")
    if not np.isfinite(z).all():
        raise ValueError("non-finite logit")
    out = np.empty(z.shape[0], dtype=np.float64)
    pos = z >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def rank_label(score_a: float, score_b: float, out_a: int, out_b: int):
    """True when the higher probability matches the higher outcome. None when the outcomes match.
    A probability gap of `SCORE_TIE` or less is a wrong ranking, not a tie to drop.
    """
    sa, sb = float(score_a), float(score_b)
    if not math.isfinite(sa) or not math.isfinite(sb):
        raise ValueError("score")
    oa, ob = int(out_a), int(out_b)
    if oa not in (-1, 0, 1) or ob not in (-1, 0, 1):
        raise ValueError("outcome")
    if oa == ob:
        return None
    if abs(sa - sb) <= SCORE_TIE:
        return False
    return (sa > sb) == (oa > ob)


def paired_battle_briers(bids, pred_mean, pred_attn, target) -> tuple[np.ndarray, np.ndarray]:
    """One Brier per battle, battles in ascending id. Each battle is the mean of its decisions."""
    b = np.asarray(bids, dtype=np.int64)
    pm = np.asarray(pred_mean, dtype=np.float64)
    pa = np.asarray(pred_attn, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    if not (len(b) == len(pm) == len(pa) == len(y)) or len(b) == 0:
        raise ValueError("brier rows")
    if not (np.isfinite(pm).all() and np.isfinite(pa).all() and np.isfinite(y).all()):
        raise ValueError("non-finite brier")
    order = np.argsort(b, kind="mergesort")
    b, pm, pa, y = b[order], pm[order], pa[order], y[order]
    cuts = np.flatnonzero(np.diff(b)) + 1
    starts = np.concatenate((np.zeros(1, dtype=np.int64), cuts))
    ends = np.concatenate((cuts, np.array([len(b)], dtype=np.int64)))
    width = (ends - starts).astype(np.float64)
    mean_b = np.add.reduceat((pm - y) ** 2, starts) / width
    attn_b = np.add.reduceat((pa - y) ** 2, starts) / width
    return mean_b, attn_b


def percentile_type7(sorted_values, p: float) -> float:
    """NumPy's default percentile (Hyndman-Fan type 7) of an ascending sequence."""
    n = len(sorted_values)
    if n < 1 or not 0.0 <= float(p) <= 1.0:
        raise ValueError("percentile")
    x = (n - 1) * float(p)
    lo = int(math.floor(x))
    hi = int(math.ceil(x))
    if lo == hi:
        return float(sorted_values[lo])
    w = x - lo
    return float(sorted_values[lo]) * (1.0 - w) + float(sorted_values[hi]) * w


def _ci(stats: np.ndarray) -> tuple[float, float]:
    stats.sort()
    return percentile_type7(stats, 0.025), percentile_type7(stats, 0.975)


def brier_ci(mean_b, attn_b, reps: int = BOOT_REPS, seed: int = BOOT_SEED) -> tuple[float, float]:
    """Paired battle bootstrap of (mean-pool Brier − attention Brier) / mean-pool Brier."""
    mb = np.asarray(mean_b, dtype=np.float64)
    ab = np.asarray(attn_b, dtype=np.float64)
    n = len(mb)
    if n == 0 or len(ab) != n or reps < 1:
        raise ValueError("bootstrap")
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    stats = np.empty(int(reps), dtype=np.float64)
    for i in range(int(reps)):
        ix = rng.integers(0, n, size=n)
        base = float(mb[ix].mean())
        stats[i] = 0.0 if base <= 1e-12 else (base - float(ab[ix].mean())) / base
    return _ci(stats)


def rank_ci(correct, reps: int = BOOT_REPS, seed: int = RANK_BOOT_SEED) -> tuple[float, float]:
    """Bootstrap of accuracy minus one half. `correct` is the decisive pairs only."""
    x = np.asarray(list(correct), dtype=np.float64)
    n = len(x)
    if n == 0 or reps < 1:
        raise ValueError("bootstrap")
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    stats = np.empty(int(reps), dtype=np.float64)
    for i in range(int(reps)):
        stats[i] = float(x[rng.integers(0, n, size=n)].mean()) - 0.5
    return _ci(stats)


def audit_split(train_ids, test_ids) -> str | None:
    """None when every id is in the split its hash names, and the two lists do not overlap."""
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
    """None when the official invocation matches this file. Otherwise a reason."""
    expect = {
        "seed": SEED,
        "train_rows": TRAIN_ROWS,
        "epochs": EPOCHS,
        "batch": BATCH,
        "rank_attempts": RANK_ATTEMPTS,
        "workers": WORKERS,
        "battles": BATTLES,
        "lr": LR,
        "temperature": TEMPERATURE,
    }
    for key, val in expect.items():
        if key not in got or got[key] != val:
            return f"{key} is {got.get(key)!r}, pre-registered {val!r}"
    return None


def closing_line(decision: str) -> str:
    if decision == "GO":
        return "Stage 1 is authorised by this result."
    return "This result does not authorise Stage 1."


def _need(sample: dict, key: str, kind):
    if key not in sample or not isinstance(sample[key], kind):
        raise ValueError(key)
    return sample[key]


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
        attempted = int(sample["n_rank_attempted"])
        scored = int(sample["n_rank_scored"])
        skips = int(sample["n_rank_harness_skips"])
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
    if attempted != RANK_ATTEMPTS:
        failed.append(f"ranking attempts {attempted}, need {RANK_ATTEMPTS}")
    if skips < 0 or skips > attempted or skips / attempted > HARNESS_SKIP_SHARE + SLACK:
        failed.append(f"ranking harness skips {skips}/{attempted}")
    if scored < RANK_SCORED_MIN or scored > attempted:
        failed.append(f"scored ranking pairs {scored}")
    decisive = sample.get("decisive", None)
    if not isinstance(decisive, (list, tuple)):
        failed.append("decisive list missing")
        decisive = []
    if len(decisive) < RANK_DECISIVE_MIN or len(decisive) > scored:
        failed.append(f"decisive ranking pairs {len(decisive)}")
    mb = np.asarray(sample.get("battle_mean", []), dtype=np.float64)
    ab = np.asarray(sample.get("battle_attn", []), dtype=np.float64)
    if len(mb) != n_test_battles or len(ab) != n_test_battles:
        failed.append("battle brier length")
    elif not (np.isfinite(mb).all() and np.isfinite(ab).all()):
        failed.append("non-finite battle brier")
    if failed:
        return {"decision": "FAILED", "reasons": failed, "summary": ""}

    base = float(mb.mean())
    other = float(ab.mean())
    if base <= MEAN_BRIER_FLOOR:
        return {"decision": "FAILED", "reasons": [f"mean-pool Brier {base}"], "summary": ""}
    rel = (base - other) / base
    lo, hi = brier_ci(mb, ab, BOOT_REPS, BOOT_SEED)
    acc = float(np.mean(np.asarray(list(decisive), dtype=np.float64)))
    rlo, rhi = rank_ci(decisive, BOOT_REPS, RANK_BOOT_SEED)
    kill = []
    if rel < REL_BAR - SLACK:
        kill.append(f"relative Brier {rel:.6f} is below {REL_BAR}")
    if not lo > 0.0:
        kill.append(f"relative Brier lower CI {lo:.6f} is not above 0")
    if not rlo > 0.0:
        kill.append(f"ranking lower CI {rlo:.6f} is not above 0")
    decision = "KILL" if kill else "GO"
    summary = (
        f"relative Brier {rel:.4f} (95% CI {lo:.4f} to {hi:.4f}); "
        f"ranking accuracy {acc:.4f} (acc-0.5 95% CI {rlo:.4f} to {rhi:.4f})"
    )
    return {
        "decision": decision,
        "reasons": kill,
        "summary": summary,
        "brier_mean": base,
        "brier_attn": other,
        "relative": rel,
        "relative_lo": lo,
        "relative_hi": hi,
        "rank_acc": acc,
        "rank_lo": rlo,
        "rank_hi": rhi,
        "n_decisive": len(decisive),
    }
