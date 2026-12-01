"""K3 Stage 0 runner. See K3-STAGE0-PREREG.md.

The trunk is loaded only to encode tokens and to sample the frozen policy.
The checkpoint critic is not read. Neither head is written back into the player.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from k3_decide import (  # noqa: E402
    BATCH, BATTLES, BOOT_REPS, CHUNK, CKPT_MD5, D_MODEL, EPOCHS, GRAD_CLIP, LR, RANK_ATTEMPTS,
    RANK_SEED0, SEED, STEP_CAP, TEMPERATURE, TEST_BATTLES_MIN, TOTAL_ROW_CAP,
    TRAIN_BATTLES_MIN, TRAIN_ROWS,
    TURN_AT, VALUE_HIDDEN, WEIGHT_DECAY, WORKERS, ADAM_B1, ADAM_B2, ADAM_EPS, Splitter,
    audit_split, closing_line, is_test_game, keep_row, official_config, paired_battle_briers,
    probabilities, rank_label, sigmoid, verdict,
)

CKPT = "/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9q-cd2030/final/02035041391.pt"
DISK_MIN = 40 * (1024 ** 3)


def feature_dtype(d: int) -> np.dtype:
    d = int(d)
    return np.dtype([
        ("field", np.float32, (d,)),
        ("mons", np.float32, (12, d)),
        ("own", np.float32, (d,)),
        ("opp", np.float32, (d,)),
        ("keep", np.uint8, (12,)),
        ("y", np.float32),
        ("bid", np.uint32),
    ])


class BinStore:
    """Append-only feature file. One row is one decision."""

    def __init__(self, path: Path, d: int):
        self.path = Path(path)
        self.dt = feature_dtype(d)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "wb")
        self.n = 0
        self.ids: list[str] = []
        self._bid: dict[str, int] = {}
        self._buf = np.zeros(256, self.dt)
        self._k = 0
        self._closed = False

    @property
    def n_battles(self) -> int:
        return len(self.ids)

    def add(self, gid: str, y: float, field, mons, own, opp, keep) -> None:
        if gid not in self._bid:
            self._bid[gid] = len(self.ids)
            self.ids.append(gid)
        i = self._k
        self._buf["field"][i] = field
        self._buf["mons"][i] = mons
        self._buf["own"][i] = own
        self._buf["opp"][i] = opp
        self._buf["keep"][i] = keep
        self._buf["y"][i] = np.float32(y)
        self._buf["bid"][i] = self._bid[gid]
        self._k += 1
        self.n += 1
        if self._k == len(self._buf):
            self._flush()

    def _flush(self) -> None:
        if self._k:
            self._f.write(self._buf[:self._k].tobytes())
            self._k = 0

    def close(self) -> None:
        if self._closed:
            return
        self._flush()
        self._f.flush()
        os.fsync(self._f.fileno())
        self._f.close()
        self._closed = True
        side = self.path.with_suffix(".ids.json")
        side.write_text(json.dumps(self.ids))

    def open_memmap(self):
        if not self._closed:
            raise RuntimeError("store is still open")
        size = self.path.stat().st_size
        if size != self.n * self.dt.itemsize:
            raise RuntimeError(f"feature file size {size} for {self.n} rows")
        if self.n == 0:
            return np.zeros(0, self.dt)
        return np.memmap(self.path, dtype=self.dt, mode="r", shape=(self.n,))


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def token_views(x, mon_num):
    """Post-norm tokens, sliced the way the production value head slices them.

    live active = present * active * (1 - fainted), then the matching mon token.
    The mean head averages all 12 tokens. This function does not average them.
    """
    import torch
    from porygon.v2.model import COL

    mn = torch.as_tensor(np.ascontiguousarray(mon_num), device=x.device, dtype=torch.float32)
    present = mn[..., COL["present"]]
    active = mn[..., COL["active"]] * present
    alive = present * (1.0 - mn[..., COL["fainted"]])
    live = (active * alive).to(dtype=x.dtype)
    field = x[:, 0]
    mons = x[:, 1:13]
    own = torch.einsum("bi,bid->bd", live[:, :6], x[:, 1:7])
    opp = torch.einsum("bi,bid->bd", live[:, 6:], x[:, 7:13])
    return field, mons, own, opp


def featurize(net, obs, device):
    """Frozen trunk, eval mode, no dropout seed. Returns CPU logits and float32 tokens."""
    import torch
    from porygon.v2.model import COL, batch_to_tensors, model_keys

    keys = model_keys(net.gen)
    missing = [k for k in keys if k not in obs]
    if missing:
        raise RuntimeError("observation is missing " + ",".join(missing[:6]))
    n = int(len(obs["action_mask"]))
    if n == 0:
        raise RuntimeError("empty observation")
    holder: dict = {}

    def hook(_module, _inputs, out):
        holder["x"] = out.detach()

    handle = net.norm.register_forward_hook(hook)
    try:
        logits, fields, mons, owns, opps = [], [], [], [], []
        for c0 in range(0, n, CHUNK):
            sl = slice(c0, min(n, c0 + CHUNK))
            part = {k: obs[k][sl] for k in keys}
            with torch.no_grad():
                out = net(batch_to_tensors(part, device), aux=False)
                x = holder["x"]
            if x.shape[1] < 13:
                raise RuntimeError("trunk returned fewer than 13 tokens")
            logits.append(out["logits"].detach().float().cpu())
            field, mon, own, opp = token_views(x, part["mon_num"])
            fields.append(field.float().cpu().numpy().astype(np.float32))
            mons.append(mon.float().cpu().numpy().astype(np.float32))
            owns.append(own.float().cpu().numpy().astype(np.float32))
            opps.append(opp.float().cpu().numpy().astype(np.float32))
    finally:
        handle.remove()
    present = obs["mon_num"][:, :, COL["present"]]
    fainted = obs["mon_num"][:, :, COL["fainted"]]
    keep = np.asarray([keep_row(present[i], fainted[i]) for i in range(n)], dtype=np.uint8)
    return (
        torch.cat(logits, 0),
        np.concatenate(fields, 0),
        np.concatenate(mons, 0),
        np.concatenate(owns, 0),
        np.concatenate(opps, 0),
        keep,
    )


def sample_actions(logits, mask, generator, temperature: float):
    """Temperature 1 matches the trainer's on-policy sampler: softmax of the masked logits."""
    import torch

    z = logits.float()
    if float(temperature) != 1.0:
        z = z / float(temperature)
    valid = torch.as_tensor(np.ascontiguousarray(mask), dtype=torch.bool)
    z = z.masked_fill(~valid, torch.finfo(torch.float32).min)
    probs = torch.softmax(z, dim=-1)
    bad = (~valid.any(-1)) | (~torch.isfinite(probs).all(-1))
    if bool(bad.any()):
        probs = probs.clone()
        probs[bad] = 0
        probs[bad, 0] = 1
    acts = torch.multinomial(probs, 1, generator=generator).squeeze(1)
    bad = bad | ~valid.gather(1, acts[:, None]).squeeze(1)
    if bool(bad.any()):
        acts = acts.clone()
        acts[bad] = valid.float().argmax(dim=-1)[bad]
    return acts.numpy().astype(np.int64), bad.numpy()


def argmax_legal(logits, mask) -> np.ndarray:
    """Smallest index wins a tie, because argmax returns the first maximum."""
    import torch

    valid = torch.as_tensor(np.ascontiguousarray(mask), dtype=torch.bool)
    z = logits.float().masked_fill(~valid, torch.finfo(torch.float32).min)
    return torch.argmax(z, dim=-1).cpu().numpy().astype(np.int64)


def _finite_row(field, mons, own, opp) -> bool:
    return bool(
        np.isfinite(field).all() and np.isfinite(mons).all()
        and np.isfinite(own).all() and np.isfinite(opp).all()
    )


def _tensors(part, device):
    import torch

    def f(name):
        return torch.from_numpy(np.ascontiguousarray(part[name].astype(np.float32))).to(device)

    keep = torch.from_numpy(np.ascontiguousarray(part["keep"].astype(np.bool_))).to(device)
    y = torch.from_numpy(np.ascontiguousarray(part["y"].astype(np.float32))).to(device)
    return f("field"), f("mons"), f("own"), f("opp"), keep, y


def train_heads(net, mean, attn, rows, batch: int, epochs: int, seed: int, device) -> None:
    import torch.nn.functional as F

    from k3_heads import adamw

    mean.to(device).train()
    attn.to(device).train()
    if net is not None and any(p.requires_grad for p in net.parameters()):
        raise RuntimeError("trunk is trainable")
    opt_m = adamw(mean, LR, WEIGHT_DECAY, (ADAM_B1, ADAM_B2), ADAM_EPS)
    opt_a = adamw(attn, LR, WEIGHT_DECAY, (ADAM_B1, ADAM_B2), ADAM_EPS)
    if net is not None:
        owned = {id(p) for p in net.parameters()}
        for opt in (opt_m, opt_a):
            for group in opt.param_groups:
                if any(id(p) in owned for p in group["params"]):
                    raise RuntimeError("optimizer holds the trunk")
    n = len(rows)
    if n < batch:
        raise RuntimeError(f"{n} train rows is below the batch")
    for epoch in range(int(epochs)):
        idx = np.arange(n, dtype=np.int64)
        np.random.Generator(np.random.PCG64(int(seed) + epoch)).shuffle(idx)
        usable = n - (n % int(batch))
        idx = idx[:usable]
        for s in range(0, usable, int(batch)):
            part = np.array(rows[idx[s:s + int(batch)]])
            field, mons, own, opp, keep, y = _tensors(part, device)
            _step(mean, opt_m, mean(field, mons), y, F)
            _step(attn, opt_a, attn(field, mons, own, opp, keep), y, F)
        print(f"epoch {epoch + 1}/{epochs} batches {usable // int(batch)}", flush=True)


def _step(module, opt, logit, y, F) -> None:
    import torch

    loss = F.binary_cross_entropy_with_logits(logit, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(module.parameters(), GRAD_CLIP)
    opt.step()


def predict_both(mean, attn, rows, device, batch: int):
    import torch

    mean.eval()
    attn.eval()
    n = len(rows)
    mean_logit = np.empty(n, dtype=np.float64)
    attn_logit = np.empty(n, dtype=np.float64)
    with torch.no_grad():
        for s in range(0, n, int(batch)):
            part = np.array(rows[s:s + int(batch)])
            field, mons, own, opp, keep, _y = _tensors(part, device)
            mean_logit[s:s + len(part)] = mean(field, mons).float().cpu().numpy()
            attn_logit[s:s + len(part)] = attn(field, mons, own, opp, keep).float().cpu().numpy()
    return mean_logit, attn_logit


def collect(net, device, out: Path, seed: int, workers: int, battles: int, own_tera: bool,
            train_rows: int, min_train_battles: int, min_test_battles: int, row_cap: int,
            temperature: float) -> dict:
    import torch
    from porygon.fastenv import DONE, NEEDS_ACTION, FastEnv

    train = BinStore(out / "train.bin", D_MODEL)
    test = BinStore(out / "test.bin", D_MODEL)
    env = FastEnv(
        "gen9randombattle", n_workers=int(workers), battles_per_worker=int(battles),
        seed=int(seed), encoder="v2", shaping=(0.0, 0.0, 0.0), max_turns=1000,
        own_tera=bool(own_tera),
    )
    if env.span != int(battles) * 2:
        env.close()
        raise RuntimeError(f"span {env.span}")
    splitter = Splitter(seed, env.span)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    open_rows: dict[int, list] = {}
    bad_games: set[str] = set()
    held: dict[str, tuple] = {}
    n_games = n_errors = n_empty = 0
    t0 = time.time()
    try:
        batch = env.reset()
        while True:
            if train.n + test.n >= int(row_cap):
                raise RuntimeError(f"row cap {row_cap} before the pre-registered sample")
            n_act = int(batch.needs_action.sum())
            if n_act == 0:
                raise RuntimeError("batch had no decision")
            rows = np.flatnonzero(batch.needs_action)
            obs = {k: v[rows] for k, v in batch.obs.items()}
            logits, field, mons, own, opp, keep = featurize(net, obs, device)
            acts, bad = sample_actions(logits, batch.mask[rows], generator, temperature)
            feat_i = 0
            for i in range(len(batch)):
                slot = int(batch.slot[i])
                flags = int(batch.flags[i])
                if flags & NEEDS_ACTION:
                    gid = splitter.on_decision(slot)
                    row_ok = (not bool(bad[feat_i])) and _finite_row(
                        field[feat_i], mons[feat_i], own[feat_i], opp[feat_i])
                    if not row_ok:
                        bad_games.add(gid)
                    else:
                        open_rows.setdefault(slot, []).append((
                            field[feat_i].copy(), mons[feat_i].copy(), own[feat_i].copy(),
                            opp[feat_i].copy(), keep[feat_i].copy(),
                        ))
                    feat_i += 1
                if flags & DONE:
                    side = slot % 2
                    gid = splitter.on_done(slot)
                    got = open_rows.pop(slot, [])
                    win = int(batch.win[i])
                    if gid is None:
                        if got:
                            n_games += 1
                            n_errors += 1
                        elif side == 0:
                            n_empty += 1
                        continue
                    if side == 0:
                        held[gid] = (win, got)
                        continue
                    win0, rows0 = held.pop(gid, (None, []))
                    n_g, n_e, n_z = _finalize(
                        gid, win0, rows0, win, got, bad_games, train, test)
                    n_games += n_g
                    n_errors += n_e
                    n_empty += n_z
            if feat_i != n_act:
                raise RuntimeError("decision count drifted")
            if (train.n >= int(train_rows) and train.n_battles >= int(min_train_battles)
                    and test.n_battles >= int(min_test_battles)):
                break
            now = time.time()
            if now - t0 > 30:
                t0 = now
                print(
                    f"collect train {train.n} rows / {train.n_battles} battles, "
                    f"test {test.n} rows / {test.n_battles} battles, "
                    f"games {n_games} errors {n_errors} empty {n_empty}",
                    flush=True,
                )
            batch = env.step(acts)
    finally:
        env.close()
        for _gid in held:
            n_games += 1
            n_errors += 1
        train.close()
        test.close()
    return {
        "n_games": n_games, "n_errors": n_errors, "n_empty": n_empty,
        "train": train, "test": test,
    }


def _finalize(gid, win0, rows0, win1, rows1, bad_games, train, test) -> tuple[int, int, int]:
    rows = [(win0, row) for row in rows0] + [(win1, row) for row in rows1]
    bad = gid in bad_games or win0 not in (-1, 0, 1) or win1 not in (-1, 0, 1)
    bad_games.discard(gid)
    if not rows and not bad:
        return 0, 0, 1
    if bad or not rows:
        return 1, 1, 0
    store = test if is_test_game(gid) else train
    for win, row in rows:
        y = (int(win) + 1) / 2.0
        store.add(gid, y, *row)
    return 1, 0, 0


def _structure(batch) -> bytes:
    return b"".join((
        np.ascontiguousarray(batch.slot).tobytes(),
        np.ascontiguousarray(batch.turn).tobytes(),
        np.ascontiguousarray(batch.flags).tobytes(),
        np.ascontiguousarray(batch.mask).tobytes(),
    ))


def _score_row(net, head, batch, index: int, device) -> float:
    import torch

    obs = {k: v[index:index + 1] for k, v in batch.obs.items()}
    _logits, field, mons, own, opp, keep = featurize(net, obs, device)
    head.eval()
    with torch.no_grad():
        logit = head(
            torch.from_numpy(field.astype(np.float32)).to(device),
            torch.from_numpy(mons.astype(np.float32)).to(device),
            torch.from_numpy(own.astype(np.float32)).to(device),
            torch.from_numpy(opp.astype(np.float32)).to(device),
            torch.from_numpy(keep.astype(np.bool_)).to(device),
        )
    return sigmoid(float(logit.detach().float().cpu()))


def _finish(env, batch, slot: int, net, head, device):
    from porygon.fastenv import DONE, NEEDS_ACTION, REJECTED

    score = None
    outcome = None
    steps = 0
    while outcome is None and steps < STEP_CAP:
        for i in range(len(batch)):
            if int(batch.slot[i]) != int(slot):
                continue
            flags = int(batch.flags[i])
            if flags & DONE:
                outcome = int(batch.win[i])
                break
            if flags & NEEDS_ACTION and score is None:
                if flags & REJECTED:
                    return None
                score = _score_row(net, head, batch, i, device)
        if outcome is not None:
            break
        if not (batch.flags & NEEDS_ACTION).any():
            return None
        rows = np.flatnonzero(batch.needs_action)
        obs = {k: v[rows] for k, v in batch.obs.items()}
        logits, *_rest = featurize(net, obs, device)
        acts = argmax_legal(logits, batch.mask[rows])
        batch = env.step(acts)
        steps += 1
    if score is None or outcome not in (-1, 0, 1):
        return None
    return score, int(outcome)


def _branch_actions(net, batch, rows, device):
    obs = {k: v[rows] for k, v in batch.obs.items()}
    logits, *_rest = featurize(net, obs, device)
    mask = batch.mask[rows]
    if not np.asarray(mask).any(axis=-1).all():
        return None
    stars = argmax_legal(logits, mask)
    acts_b = stars.copy()
    chosen = None
    for k, r in enumerate(rows):
        if int(batch.turn[r]) < TURN_AT:
            continue
        legal = np.flatnonzero(mask[k])
        if len(legal) < 2:
            continue
        alt = legal[legal != int(stars[k])]
        if len(alt) == 0:
            continue
        acts_b[k] = int(alt[0])
        chosen = int(batch.slot[r])
        break
    return stars, acts_b, chosen


def one_ranking_game(seed: int, net, head, device, own_tera: bool) -> dict:
    from porygon.fastenv import DONE, FastEnv

    kw = dict(
        battle_format="gen9randombattle", n_workers=1, battles_per_worker=1, seed=int(seed),
        encoder="v2", shaping=(0.0, 0.0, 0.0), max_turns=1000, own_tera=bool(own_tera),
    )
    try:
        with FastEnv(**kw) as env_a, FastEnv(**kw) as env_b:
            ba, bb = env_a.reset(), env_b.reset()
            for _step in range(STEP_CAP):
                if (ba.flags & DONE).any() or (bb.flags & DONE).any():
                    return {"status": "no_branch", "seed": int(seed)}
                if _structure(ba) != _structure(bb):
                    return {"status": "diverge", "seed": int(seed)}
                rows = np.flatnonzero(ba.needs_action)
                if len(rows) == 0:
                    return {"status": "empty", "seed": int(seed)}
                branched = _branch_actions(net, ba, rows, device)
                if branched is None:
                    return {"status": "empty", "seed": int(seed)}
                acts_a, acts_b, slot = branched
                ba = env_a.step(acts_a)
                bb = env_b.step(acts_b)
                if slot is None:
                    continue
                left = _finish(env_a, ba, slot, net, head, device)
                right = _finish(env_b, bb, slot, net, head, device)
                if left is None or right is None:
                    return {"status": "terminal", "seed": int(seed)}
                score_a, out_a = left
                score_b, out_b = right
                return {
                    "status": "scored", "seed": int(seed), "score_a": score_a, "score_b": score_b,
                    "out_a": out_a, "out_b": out_b,
                    "label": rank_label(score_a, score_b, out_a, out_b),
                }
        return {"status": "timeout", "seed": int(seed)}
    except Exception as e:
        traceback.print_exc()
        return {"status": "crash", "seed": int(seed), "error": f"{type(e).__name__}: {e}"[:300]}


def rank_games(net, head, device, own_tera: bool, attempts: int, seed0: int) -> list[dict]:
    out = []
    for i in range(int(attempts)):
        rec = one_ranking_game(int(seed0) + i, net, head, device, own_tera)
        out.append(rec)
        if (i + 1) % 25 == 0 or i + 1 == int(attempts):
            print(f"rank {i + 1}/{attempts} last {rec['status']}", flush=True)
    return out


def load_net(path: Path, device: str):
    from porygon.v2.model import load

    net = load(str(path), device)
    net.eval()
    net.requires_grad_(False)
    d = int(net.cfg["d_model"])
    vh = int(net.cfg["value_hidden"])
    if d != D_MODEL or vh != VALUE_HIDDEN or int(net.gen) != 9:
        raise RuntimeError(f"checkpoint shape d={d} vh={vh} gen={net.gen}")
    return net


def gpu_name() -> str:
    import torch
    if not torch.cuda.is_available():
        return ""
    return torch.cuda.get_device_name(0)


def _refuse_gpu(name: str) -> bool:
    import re
    return re.search(r"\bA[34]0\b", name or "") is not None


def _clean(out: Path) -> None:
    for name in (
        "train.bin", "test.bin", "train.ids.json", "test.ids.json", "heads.pt",
        "battles.npz", "rank.jsonl", "metrics.json", "metrics.json.tmp",
        "VERDICT.txt", "VERDICT.txt.tmp",
    ):
        p = out / name
        if p.exists():
            p.unlink()


def _write_verdict(out: Path, body: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    metrics = {k: v for k, v in body.items() if k != "decisive"}
    tmp = out / "metrics.json.tmp"
    tmp.write_text(json.dumps(_jsonify(metrics), indent=1))
    os.replace(tmp, out / "metrics.json")
    lines = [f"DECISION: {body['decision']}", *body.get("reasons", [])]
    if body.get("summary"):
        lines.append(body["summary"])
    lines.append(closing_line(body["decision"]))
    v = out / "VERDICT.txt.tmp"
    v.write_text("\n".join(lines) + "\n")
    os.replace(v, out / "VERDICT.txt")


def _jsonify(x):
    if isinstance(x, dict):
        return {str(k): _jsonify(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonify(v) for v in x]
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.ndarray):
        return [_jsonify(v) for v in x.tolist()]
    return x


def _fail(out: Path, reason: str) -> int:
    _write_verdict(out, {"decision": "FAILED", "reasons": [reason], "summary": ""})
    print(f"DECISION: FAILED\n{reason}", flush=True)
    return 0


def _ranking_sample(records: list[dict]) -> dict:
    harness = {"diverge", "timeout", "empty", "crash"}
    protocol = {"no_branch", "terminal"}
    decisive = []
    scored = skips = protocol_n = 0
    for rec in records:
        status = rec["status"]
        if status == "scored":
            scored += 1
            if rec.get("label") is not None:
                decisive.append(bool(rec["label"]))
        elif status in harness:
            skips += 1
        elif status in protocol:
            protocol_n += 1
        else:
            raise RuntimeError(f"unknown ranking status {status}")
    if scored + skips + protocol_n != len(records):
        raise RuntimeError("ranking statuses do not add up")
    return {"n_rank_scored": scored, "n_rank_harness_skips": skips, "decisive": decisive}


def run_measurement(args, official: bool) -> dict:
    import torch
    from k3_heads import fresh_heads

    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    name = gpu_name()
    if official and (device != "cuda" or _refuse_gpu(name)):
        raise RuntimeError(f"refusing to run on {name or device}")
    ckpt = Path(args.ckpt)
    if official and file_md5(ckpt) != CKPT_MD5:
        raise RuntimeError("checkpoint md5")
    if official and shutil.disk_usage(args.out).free < DISK_MIN:
        raise RuntimeError("not enough disk for the feature files")
    net = load_net(ckpt, device)
    own = bool(getattr(net, "own_tera_visible", False))
    print(f"device {device} gpu {name or 'none'} own_tera {own}", flush=True)
    got = collect(
        net, device, args.out, args.seed, args.workers, args.battles, own,
        args.train_rows, TRAIN_BATTLES_MIN if official else 1,
        TEST_BATTLES_MIN if official else 1, TOTAL_ROW_CAP if official else 200_000,
        args.temperature,
    )
    leak = audit_split(got["train"].ids, got["test"].ids)
    if leak:
        raise RuntimeError(leak)
    if len(got["train"].open_memmap()) != got["train"].n:
        raise RuntimeError("train file length")
    train_mm = got["train"].open_memmap()
    test_mm = got["test"].open_memmap()
    mean, attn = fresh_heads(D_MODEL, VALUE_HIDDEN, args.seed)
    train_heads(net, mean, attn, train_mm, args.batch, args.epochs, args.seed, device)
    args.out.mkdir(parents=True, exist_ok=True)
    head_path = args.out / "heads.pt"
    torch.save({
        "d": D_MODEL, "vh": VALUE_HIDDEN, "seed": int(args.seed),
        "mean": mean.state_dict(), "attn": attn.state_dict(), "own_tera_visible": own,
    }, head_path)
    mean_logit, attn_logit = predict_both(mean, attn, test_mm, device, args.batch)
    pm = probabilities(mean_logit)
    pa = probabilities(attn_logit)
    bids = np.array(test_mm["bid"], dtype=np.int64)
    target = np.array(test_mm["y"], dtype=np.float64)
    battle_mean, battle_attn = paired_battle_briers(bids, pm, pa, target)
    if len(battle_mean) != got["test"].n_battles:
        raise RuntimeError("test battle count drifted")
    np.savez(
        args.out / "battles.npz",
        battle_mean=np.asarray(battle_mean), battle_attn=np.asarray(battle_attn),
    )
    records = rank_games(net, attn, device, own, args.rank_attempts, RANK_SEED0)
    (args.out / "rank.jsonl").write_text("".join(json.dumps(_jsonify(r)) + "\n" for r in records))
    ranked = _ranking_sample(records)
    return {
        "n_train": got["train"].n,
        "n_train_battles": got["train"].n_battles,
        "n_test": got["test"].n,
        "n_test_battles": got["test"].n_battles,
        "n_games": got["n_games"],
        "n_errors": got["n_errors"],
        "n_empty": got["n_empty"],
        "n_rank_attempted": len(records),
        "battle_mean": battle_mean,
        "battle_attn": battle_attn,
        "own_tera_visible": own,
        "heads_md5": file_md5(head_path),
        "gpu": name,
        "device": device,
        **ranked,
    }


def self_check(args) -> int:
    import torch
    from porygon.fastenv import FastEnv

    torch.set_num_threads(1)
    name = gpu_name()
    if not torch.cuda.is_available() or _refuse_gpu(name):
        print(f"self-check refusing {name or 'cpu'}", flush=True)
        return 1
    if file_md5(Path(args.ckpt)) != CKPT_MD5:
        print("self-check checkpoint md5", flush=True)
        return 1
    net = load_net(Path(args.ckpt), "cuda")
    own = bool(getattr(net, "own_tera_visible", False))
    splitter = Splitter(SEED, 2)
    assert splitter.on_decision(0) == splitter.on_decision(1)
    env = FastEnv(
        "gen9randombattle", n_workers=1, battles_per_worker=1, seed=SEED, encoder="v2",
        shaping=(0.0, 0.0, 0.0), max_turns=1000, own_tera=own,
    )
    try:
        batch = env.reset()
        rows = np.flatnonzero(batch.needs_action)
        if len(rows) == 0:
            print("self-check: no decision", flush=True)
            return 1
        obs = {k: v[rows] for k, v in batch.obs.items()}
        logits, field, mons, _own, _opp, keep = featurize(net, obs, "cuda")
        if field.shape != (len(rows), D_MODEL) or mons.shape != (len(rows), 12, D_MODEL):
            print(f"self-check shapes {field.shape} {mons.shape}", flush=True)
            return 1
        if keep.shape != (len(rows), 12) or logits.shape[0] != len(rows):
            print("self-check mask", flush=True)
            return 1
        if any(p.requires_grad for p in net.parameters()):
            print("self-check trunk grad", flush=True)
            return 1
    finally:
        env.close()
    print("OK", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--official", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--train-rows", type=int, default=TRAIN_ROWS)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--rank-attempts", type=int, default=RANK_ATTEMPTS)
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--battles", type=int, default=BATTLES)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--temperature", type=float, default=TEMPERATURE)
    args = ap.parse_args()
    flags = (args.official, args.smoke, args.self_check)
    if sum(bool(x) for x in flags) != 1:
        print("choose one of --official, --smoke, --self-check", flush=True)
        return 1
    if args.self_check:
        try:
            return self_check(args)
        except Exception:
            traceback.print_exc()
            return 1
    if args.smoke:
        args.train_rows = 2048
        args.epochs = 1
        args.batch = 512
        args.rank_attempts = 2
        args.workers = 1
        args.battles = 2
        args.seed = SEED
        args.temperature = TEMPERATURE
    if args.official:
        if (args.out / "VERDICT.txt").is_file() and (args.out / "VERDICT.txt").stat().st_size > 0:
            print("result already present", flush=True)
            return 0
        reason = official_config({
            "seed": args.seed, "train_rows": args.train_rows, "epochs": args.epochs,
            "batch": args.batch, "rank_attempts": args.rank_attempts, "workers": args.workers,
            "battles": args.battles, "lr": args.lr, "temperature": args.temperature,
        })
        if reason:
            return _fail(args.out, reason)
        if args.ckpt != CKPT:
            return _fail(args.out, "checkpoint path")
        _clean(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        measured = run_measurement(args, args.official)
    except Exception as e:
        traceback.print_exc()
        if args.official:
            return _fail(args.out, f"{type(e).__name__}: {e}")
        return 1
    body = {
        "smoke": bool(args.smoke),
        "n_train": measured["n_train"],
        "n_test": measured["n_test"],
        "n_train_battles": measured["n_train_battles"],
        "n_test_battles": measured["n_test_battles"],
        "n_games": measured["n_games"],
        "n_errors": measured["n_errors"],
        "n_empty": measured["n_empty"],
        "n_rank_attempted": measured["n_rank_attempted"],
        "n_rank_scored": measured["n_rank_scored"],
        "n_rank_harness_skips": measured["n_rank_harness_skips"],
        "n_decisive": len(measured["decisive"]),
        "own_tera_visible": measured["own_tera_visible"],
        "heads_md5": measured["heads_md5"],
        "gpu": measured["gpu"],
        "device": measured["device"],
        "wall_s": round(time.time() - t0, 1),
        "boot_reps": BOOT_REPS,
    }
    if args.smoke:
        (args.out / "smoke.json").write_text(json.dumps(_jsonify(body), indent=1) + "\n")
        print("smoke done", flush=True)
        return 0
    sample = dict(body)
    sample["battle_mean"] = measured["battle_mean"]
    sample["battle_attn"] = measured["battle_attn"]
    sample["decisive"] = measured["decisive"]
    decided = verdict(sample)
    body.update(decided)
    body.pop("decisive", None)
    _write_verdict(args.out, body)
    print(f"DECISION: {decided['decision']}", flush=True)
    if decided.get("summary"):
        print(decided["summary"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
