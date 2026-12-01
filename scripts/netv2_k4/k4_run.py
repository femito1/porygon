"""K4 Stage 0 runner. See K4-STAGE0-PREREG.md.

The trunk and the policy stay at the cd@2030 weights. Two fresh critics are fit
on terminal outcomes. The policy gradient is then scored with each critic's
advantages. Nothing is written back into the player.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from k4_decide import (  # noqa: E402
    BATCH, BATTLES, BOOT_REPS, CKPT_MD5, D_MODEL, EPOCHS, GRAD_BATCH,
    GRAD_EPOCHS, GRAD_SEED0, LR, N_ROLLOUTS, PROJ_DIM, ROLLOUT_N, SEED,
    TEST_BATTLES_MIN, TOTAL_ROW_CAP, TRAIN_BATTLES_MIN, TRAIN_ROWS, VALUE_HIDDEN,
    WORKERS, Z_FIELDS, Z_MONS, SRHT, SeatLedger, audit_split,
    closing_line, gae, game_id, is_test_game, match_rms, official_config,
    relative_mse, rollout_reference, verdict,
)

CKPT = "/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9q-cd2030/final/02035041391.pt"
DISK_MIN = 50 * (1024 ** 3)
CHUNK = 128
MICRO = 2048


class Splitter:
    """One battle slot per worker. k advances on side 0's terminal row."""

    def __init__(self, seed: int):
        self.seed = int(seed)
        self._k: dict[int, int] = {}
        self._active: dict[int, int] = {}

    def _worker(self, slot: int, span: int) -> int:
        return int(slot) // int(span)

    def on_decision(self, slot: int, span: int) -> str:
        worker = self._worker(slot, span)
        if int(slot) not in self._active:
            self._active[int(slot)] = self._k.get(worker, 0)
        return game_id(self.seed, worker, self._active[int(slot)])

    def on_done(self, slot: int, span: int) -> str | None:
        worker = self._worker(slot, span)
        gid = None
        if int(slot) in self._active:
            gid = game_id(self.seed, worker, self._active.pop(int(slot)))
        if int(slot) % 2 == 0:
            self._k[worker] = self._k.get(worker, 0) + 1
        return gid

    def k_of(self, slot: int, span: int) -> int:
        if int(slot) not in self._active:
            raise RuntimeError("decision before an id")
        return int(self._active[int(slot)])


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def embed_sizes() -> dict[str, int]:
    from porygon.v2.spec import VOCAB_SIZES
    return {
        "species": int(VOCAB_SIZES["species"]),
        "item": int(VOCAB_SIZES["items"]),
        "ability": int(VOCAB_SIZES["abilities"]),
        "move": int(VOCAB_SIZES["moves"]),
        "tera": 19,
    }


def z_ok(z, sizes: dict[str, int]) -> bool:
    names = ("species", "item", "ability", "move", "move", "move", "move", "tera")
    arr = np.asarray(z)
    if arr.shape != (Z_MONS, Z_FIELDS):
        return False
    for i, name in enumerate(names):
        col = arr[:, i]
        if np.any(col < 0) or np.any(col >= sizes[name]):
            return False
    return True


class TeamClient:
    def __init__(self, js_dir: str):
        env = os.environ.copy()
        env["K4_JS"] = js_dir
        self.proc = subprocess.Popen(
            ["node", str(HERE / "k4_teams.js")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=env, text=True, bufsize=1,
        )
        self._cache: dict[tuple[int, int], list] = {}

    def both(self, worker_seed: int, k: int):
        key = (int(worker_seed), int(k))
        if key not in self._cache:
            assert self.proc.stdin is not None and self.proc.stdout is not None
            self.proc.stdin.write(f"{int(worker_seed)} {int(k)}\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
            if not line:
                err = self.proc.stderr.read() if self.proc.stderr else ""
                raise RuntimeError(f"team helper closed: {err[:400]}")
            self._cache[key] = json.loads(line)
        return self._cache[key]

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()


def token_views(x, mon_num):
    import torch
    from porygon.v2.model import COL
    mn = torch.as_tensor(np.ascontiguousarray(mon_num), device=x.device, dtype=torch.float32)
    present = mn[..., COL["present"]]
    active = mn[..., COL["active"]] * present
    alive = present * (1.0 - mn[..., COL["fainted"]])
    live = (active * alive).to(dtype=x.dtype)
    return x[:, 0], x[:, 1:13]


def featurize(net, obs, device):
    import torch
    from porygon.v2.model import batch_to_tensors, model_keys
    keys = model_keys(net.gen)
    n = int(len(obs["action_mask"]))
    holder: dict = {}

    def hook(_m, _i, out):
        holder["x"] = out.detach()

    handle = net.norm.register_forward_hook(hook)
    try:
        logits, fields, mons = [], [], []
        for c0 in range(0, n, CHUNK):
            sl = slice(c0, min(n, c0 + CHUNK))
            part = {k: obs[k][sl] for k in keys}
            with torch.no_grad():
                out = net(batch_to_tensors(part, device), aux=False)
                x = holder["x"]
            logits.append(out["logits"].detach().float().cpu())
            field, mon = token_views(x, part["mon_num"])
            fields.append(field.float().cpu().numpy().astype(np.float32))
            mons.append(mon.float().cpu().numpy().astype(np.float32))
    finally:
        handle.remove()
    return torch.cat(logits, 0), np.concatenate(fields, 0), np.concatenate(mons, 0)


def sample_actions(logits, mask, generator, temperature: float):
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


def _dtype(d: int) -> np.dtype:
    return np.dtype([
        ("field", np.float32, (d,)),
        ("mons", np.float32, (12, d)),
        ("z", np.int16, (Z_MONS, Z_FIELDS)),
        ("y", np.float32),
        ("bid", np.uint32),
    ])


class BinStore:
    def __init__(self, path: Path, d: int):
        self.path = Path(path)
        self.dt = _dtype(d)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "wb")
        self.n = 0
        self.ids: list[str] = []
        self._bid: dict[str, int] = {}
        self._buf = np.zeros(256, self.dt)
        self._k = 0

    @property
    def n_battles(self) -> int:
        return len(self.ids)

    def add(self, gid: str, y: float, field, mons, z) -> None:
        if gid not in self._bid:
            self._bid[gid] = len(self.ids)
            self.ids.append(gid)
        i = self._k
        self._buf["field"][i] = field
        self._buf["mons"][i] = mons
        self._buf["z"][i] = z
        self._buf["y"][i] = np.float32(y)
        self._buf["bid"][i] = self._bid[gid]
        self._k += 1
        self.n += 1
        if self._k == len(self._buf):
            self._flush()

    def _flush(self) -> None:
        if self._k:
            self._buf[:self._k].tofile(self._f)
            self._k = 0

    def close(self) -> None:
        self._flush()
        self._f.close()
        side = self.path.with_suffix(".ids.json")
        side.write_text(json.dumps(self.ids))

    def open_memmap(self):
        return np.memmap(self.path, dtype=self.dt, mode="r", shape=(self.n,))


def _finalize(gid, win0, rows0, win1, rows1, bad, train, test) -> tuple[int, int, int]:
    rows = [(win0, row) for row in rows0] + [(win1, row) for row in rows1]
    bad_row = gid in bad or win0 not in (-1, 0, 1) or win1 not in (-1, 0, 1)
    bad.discard(gid)
    if not rows and not bad_row:
        return 0, 0, 1
    if bad_row or not rows:
        return 1, 1, 0
    store = test if is_test_game(gid) else train
    for win, row in rows:
        store.add(gid, (int(win) + 1) / 2.0, *row)
    return 1, 0, 0


def collect_fit(net, device, out: Path, seed: int, workers: int, battles: int, own_tera: bool,
                train_rows: int, min_train_battles: int, min_test_battles: int, row_cap: int,
                temperature: float, teams: TeamClient, sizes: dict[str, int]) -> dict:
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
    splitter = Splitter(seed)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    open_rows: dict[int, list] = {}
    bad: set[str] = set()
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
            logits, field, mons = featurize(net, obs, device)
            acts, bad_act = sample_actions(logits, batch.mask[rows], generator, temperature)
            feat_i = 0
            for i in range(len(batch)):
                slot = int(batch.slot[i])
                flags = int(batch.flags[i])
                if flags & NEEDS_ACTION:
                    gid = splitter.on_decision(slot, env.span)
                    worker = slot // env.span
                    side = slot % 2
                    k = splitter.k_of(slot, env.span)
                    both = teams.both(int(seed) * 1000 + worker, k)
                    z = np.asarray(both[1 - side], dtype=np.int16)
                    finite = np.isfinite(field[feat_i]).all() and np.isfinite(mons[feat_i]).all()
                    if bool(bad_act[feat_i]) or not finite or not z_ok(z, sizes):
                        bad.add(gid)
                    else:
                        open_rows.setdefault(slot, []).append((
                            field[feat_i].copy(), mons[feat_i].copy(), z.copy(),
                        ))
                    feat_i += 1
                if flags & DONE:
                    side = slot % 2
                    gid = splitter.on_done(slot, env.span)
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
                    n_g, n_e, n_z = _finalize(gid, win0, rows0, win, got, bad, train, test)
                    n_games += n_g
                    n_errors += n_e
                    n_empty += n_z
            if feat_i != n_act:
                raise RuntimeError("decision count drifted")
            if (train.n >= int(train_rows) and train.n_battles >= int(min_train_battles)
                    and test.n_battles >= int(min_test_battles)):
                break
            if time.time() - t0 > 30:
                t0 = time.time()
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


def _tensors(part, device, with_z: bool):
    import torch
    field = torch.from_numpy(np.ascontiguousarray(part["field"].astype(np.float32))).to(device)
    mons = torch.from_numpy(np.ascontiguousarray(part["mons"].astype(np.float32))).to(device)
    y = torch.from_numpy(np.ascontiguousarray(part["y"].astype(np.float32))).to(device)
    if not with_z:
        return field, mons, y
    z = torch.from_numpy(np.ascontiguousarray(part["z"].astype(np.int64))).to(device)
    return field, mons, z, y


def train_heads(net, pub, priv, rows, batch: int, epochs: int, seed: int, device) -> None:
    import torch
    import torch.nn.functional as F
    from k4_heads import adamw
    pub.to(device).train()
    priv.to(device).train()
    if any(p.requires_grad for p in net.parameters()):
        raise RuntimeError("trunk is trainable")
    opt_p = adamw(pub, LR, 0.01, (0.9, 0.999), 1e-8)
    opt_v = adamw(priv, LR, 0.01, (0.9, 0.999), 1e-8)
    owned = {id(p) for p in net.parameters()}
    for opt in (opt_p, opt_v):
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
            field, mons, y = _tensors(part, device, False)
            _step(pub, opt_p, pub(field, mons), y, F)
            field, mons, z, y = _tensors(part, device, True)
            _step(priv, opt_v, priv(field, mons, z), y, F)
        print(f"epoch {epoch + 1}/{epochs} batches {usable // int(batch)}", flush=True)


def _step(module, opt, logit, y, F) -> None:
    import torch
    loss = F.binary_cross_entropy_with_logits(logit, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(module.parameters(), 0.5)
    opt.step()


def _values(pub, priv, field, mons, z, device) -> tuple[np.ndarray, np.ndarray]:
    import torch
    pub.eval()
    priv.eval()
    with torch.no_grad():
        ft = torch.from_numpy(np.ascontiguousarray(field)).to(device)
        mt = torch.from_numpy(np.ascontiguousarray(mons)).to(device)
        zt = torch.from_numpy(np.ascontiguousarray(z.astype(np.int64))).to(device)
        # The trainer bootstraps tanh(logit / 2), the same `value` the policy gradient sees.
        vp = torch.tanh(pub(ft, mt).float() / 2).cpu().numpy()
        vv = torch.tanh(priv(ft, mt, zt).float() / 2).cpu().numpy()
    return vp, vv


def advantages_from_segments(segments, field, mons, z, pub, priv, device) -> tuple[np.ndarray, np.ndarray]:
    """GAE per finished segment, then causal RMS matching of the privileged side."""
    pub_adv = np.zeros(len(field), np.float64)
    priv_adv = np.zeros(len(field), np.float64)
    for idxs, reward, done in segments:
        sl = np.asarray(idxs, dtype=np.int64)
        vp, vv = _values(pub, priv, field[sl], mons[sl], z[sl], device)
        ap = gae(reward, vp, done)
        av = gae(reward, vv, done)
        pub_adv[sl] = ap
        priv_adv[sl] = match_rms(ap, av)
    return pub_adv, priv_adv


def collect_rollout(net, device, seed, own_tera, teams, sizes, workers, need, temperature):
    """One worker and one battle slot, until finished games hold at least `need` decisions.

    The caller computes GAE on each whole seat segment, then keeps a prefix. A game is
    dropped, both seats, when any sampled action was illegal or a feature was not finite.
    """
    import torch
    from porygon.fastenv import DONE, NEEDS_ACTION, FastEnv
    from porygon.v2.model import model_keys
    keys = model_keys(net.gen)
    env = FastEnv(
        "gen9randombattle", n_workers=int(workers), battles_per_worker=1, seed=int(seed),
        encoder="v2", shaping=(0.0, 0.0, 0.0), max_turns=1000, own_tera=bool(own_tera),
    )
    splitter = Splitter(seed)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    cap = int(need) + 16384
    obs_buf = None
    mask_buf = None
    field = np.zeros((cap, D_MODEL), np.float32)
    mons = np.zeros((cap, 12, D_MODEL), np.float32)
    zbuf = np.zeros((cap, Z_MONS, Z_FIELDS), np.int16)
    action = np.zeros(cap, np.int64)
    poisoned = np.zeros(cap, np.bool_)
    gids: list[str] = []
    ledger = SeatLedger()
    bad_games: set[str] = set()
    try:
        batch = env.reset()
        guard = 0
        while True:
            guard += 1
            if guard > 400000:
                raise RuntimeError("rollout did not finish")
            # Stop once enough decisions sit in finished games that are not yet known to be bad.
            good = 0
            for sl in ledger.closed:
                if gids[sl[0]] not in bad_games:
                    good += len(sl)
            if good >= int(need):
                break
            n_act = int(batch.needs_action.sum())
            if n_act == 0:
                raise RuntimeError("rollout batch had no decision")
            rows = np.flatnonzero(batch.needs_action)
            obs = {k: v[rows] for k, v in batch.obs.items()}
            logits, feat_f, feat_m = featurize(net, obs, device)
            acts, bad_act = sample_actions(logits, batch.mask[rows], generator, temperature)
            if obs_buf is None:
                obs_buf = {k: np.empty((cap, *np.shape(obs[k])[1:]), obs[k].dtype) for k in keys}
                mask_buf = np.empty((cap, batch.mask.shape[1]), np.float32)
            feat_i = 0
            for i in range(len(batch)):
                slot = int(batch.slot[i])
                flags = int(batch.flags[i])
                decision = bool(flags & NEEDS_ACTION)
                done = bool(flags & DONE)
                idx = ledger.row(slot, float(batch.reward[i]), decision, done)
                if done:
                    splitter.on_done(slot, env.span)
                if idx is None:
                    continue
                gid = splitter.on_decision(slot, env.span)
                worker = slot // env.span
                k = splitter.k_of(slot, env.span)
                both = teams.both(int(seed) * 1000 + worker, k)
                zz = np.asarray(both[1 - (slot % 2)], dtype=np.int16)
                finite = bool(np.isfinite(feat_f[feat_i]).all() and np.isfinite(feat_m[feat_i]).all())
                if bool(bad_act[feat_i]) or not finite or not z_ok(zz, sizes):
                    bad_games.add(gid)
                if idx is None or idx >= cap:
                    raise RuntimeError("rollout buffer full")
                for key in keys:
                    obs_buf[key][idx] = obs[key][feat_i]
                mask_buf[idx] = batch.mask[rows][feat_i]
                field[idx] = feat_f[feat_i]
                mons[idx] = feat_m[feat_i]
                zbuf[idx] = zz
                action[idx] = int(acts[feat_i])
                poisoned[idx] = bool(bad_act[feat_i]) or not finite or not z_ok(zz, sizes)
                gids.append(gid)
                if len(gids) != idx + 1:
                    raise RuntimeError("decision index drifted")
                feat_i += 1
            if feat_i != n_act:
                raise RuntimeError("rollout decision count drifted")
            batch = env.step(acts)
    finally:
        env.close()
    chosen = []
    for sl in ledger.closed:
        if gids[sl[0]] in bad_games or any(poisoned[j] for j in sl):
            continue
        if ledger.done[sl[-1]] != 1.0:
            continue
        chosen.append(sl)
    order = [j for sl in chosen for j in sl]
    if len(order) < int(need):
        raise RuntimeError(f"rollout kept {len(order)} decisions, need {need}")
    remap = {old: i for i, old in enumerate(order)}
    reward = np.asarray(ledger.reward, np.float64)
    done = np.asarray(ledger.done, np.float64)
    segs = [([remap[j] for j in sl], reward[sl].copy(), done[sl].copy()) for sl in chosen]
    src = np.asarray(order, dtype=np.int64)
    obs_out = {k: np.ascontiguousarray(obs_buf[k][src]) for k in keys}
    obs_out["action_mask"] = np.ascontiguousarray(mask_buf[src])
    return {
        "obs": obs_out,
        "field": np.ascontiguousarray(field[src]),
        "mons": np.ascontiguousarray(mons[src]),
        "z": np.ascontiguousarray(zbuf[src]),
        "action": np.ascontiguousarray(action[src]),
        "segments": segs,
        "n": len(src),
    }


class _PPO:
    adv_clip = 0.0
    clip_range = 0.1


def _standardize(adv: np.ndarray) -> np.ndarray:
    a = np.asarray(adv, dtype=np.float64)
    if len(a) < 2:
        return a.copy()
    return (a - a.mean()) / (a.std() + 1e-8)


def policy_flat(net, obs, action, adv, device) -> np.ndarray:
    """Score-weighted policy gradient. `adv` is a numpy constant, already standardized."""
    import torch
    from porygon.v2.model import batch_to_tensors, model_keys
    from porygon.v2.train import ppo_losses
    keys = model_keys(net.gen)
    mask = obs["action_mask"]
    adv_t = torch.as_tensor(np.ascontiguousarray(adv), dtype=torch.float32, device=device)
    if adv_t.requires_grad:
        raise RuntimeError("advantage carries grad")
    act = torch.as_tensor(np.ascontiguousarray(action), dtype=torch.int64, device=device)
    params = [p for p in net.parameters() if p.requires_grad]
    acc = [torch.zeros(p.shape, device=device, dtype=torch.float32) for p in params]
    n = len(action)
    for c0 in range(0, n, MICRO):
        sub = slice(c0, min(n, c0 + MICRO))
        w = (sub.stop - sub.start) / n
        part = {k: obs[k][sub] for k in keys}
        batch = batch_to_tensors(part, device)
        out = net(batch, aux=False)
        logp = torch.log_softmax(out["logits"].float(), -1)
        chosen = logp.gather(1, act[sub][:, None]).squeeze(1)
        # `ret` is read by the value term and is not part of pg. pg is the only term differentiated.
        mb = {
            "action": act[sub],
            "adv": adv_t[sub],
            "logp": chosen.detach(),
            "action_mask": torch.as_tensor(np.ascontiguousarray(mask[sub]), dtype=torch.float32, device=device),
            "ret": torch.zeros(sub.stop - sub.start, dtype=torch.float32, device=device),
        }
        loss = ppo_losses(out, mb, _PPO(), normalized=True)["pg"]
        grads = torch.autograd.grad(w * loss, params, allow_unused=True)
        for a, g in zip(acc, grads):
            if g is not None:
                a.add_(g.float())
        del out, loss, grads
    flat = torch.cat([g.flatten() for g in acc]).detach().cpu().numpy().astype(np.float64)
    return flat


def leakage_clear(net, priv, obs, action, adv, device) -> bool:
    """The privileged module is not in the score-gradient graph."""
    import torch
    priv.zero_grad(set_to_none=True)
    policy_flat(net, obs, action, adv, device)
    for p in priv.parameters():
        if p.grad is not None and float(p.grad.detach().abs().sum()) != 0.0:
            return False
    return True


def grad_rollout(net, obs, action, adv, device, batch: int, epochs: int, seed: int, projector):
    n = len(action)
    full = _standardize(adv)
    ref = policy_flat(net, obs, action, full, device)
    ref_p = projector.apply(ref)
    vecs = []
    if int(batch) < 1 or n < int(batch):
        raise RuntimeError(f"{n} rows is below the gradient batch {batch}")
    for epoch in range(int(epochs)):
        idx = np.arange(n, dtype=np.int64)
        np.random.Generator(np.random.PCG64(int(seed) + 10007 * epoch)).shuffle(idx)
        usable = n - (n % int(batch))
        idx = idx[:usable]
        for s in range(0, usable, int(batch)):
            sl = idx[s:s + int(batch)]
            part = {k: v[sl] for k, v in obs.items()}
            flat = policy_flat(net, part, action[sl], _standardize(adv[sl]), device)
            vecs.append(projector.apply(flat))
    return ref_p, np.stack(vecs, axis=0)


def run_gradients(net, pub, priv, device, teams, sizes, own_tera, workers, n_roll, need, seed0, batch, epochs):
    net.requires_grad_(True)
    net.eval()
    pub.eval()
    priv.eval()
    n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    projector = SRHT(n_params, PROJ_DIM, SEED)
    full_pub, full_priv = [], []
    batches_pub, batches_priv = [], []
    ids = []
    for r in range(int(n_roll)):
        seed = int(seed0) + r
        got = collect_rollout(net, device, seed, own_tera, teams, sizes, workers, need, 1.0)
        pub_adv, priv_adv = advantages_from_segments(
            got["segments"], got["field"], got["mons"], got["z"], pub, priv, device,
        )
        # Whole-segment GAE, then the pre-registered prefix. A cut through the last
        # segment keeps that segment's bootstrap.
        n_keep = int(need)
        covered = np.zeros(got["n"], dtype=bool)
        for sl, _rw, _dn in got["segments"]:
            covered[sl] = True
        if got["n"] < n_keep or not covered[:n_keep].all():
            raise RuntimeError("gradient prefix is not covered by a finished segment")
        obs = {k: v[:n_keep] for k, v in got["obs"].items()}
        action = got["action"][:n_keep]
        pub_adv = pub_adv[:n_keep]
        priv_adv = priv_adv[:n_keep]
        take = min(32, n_keep)
        if not leakage_clear(net, priv, {k: v[:take] for k, v in obs.items()},
                             action[:take], _standardize(pub_adv)[:take], device):
            raise RuntimeError("privileged input reached the actor gradient")
        rp, bp = grad_rollout(net, obs, action, pub_adv, device, batch, epochs, seed, projector)
        rv, bv = grad_rollout(net, obs, action, priv_adv, device, batch, epochs, seed, projector)
        full_pub.append(rp)
        full_priv.append(rv)
        batches_pub.append(bp)
        batches_priv.append(bv)
        ids.append(np.full(len(bp), r, dtype=np.int64))
        print(f"rollout {r + 1}/{n_roll} rows {got['n']} batches {len(bp)}", flush=True)
        del got
    return {
        "full_pub": np.stack(full_pub),
        "full_priv": np.stack(full_priv),
        "grads_pub": np.concatenate(batches_pub),
        "grads_priv": np.concatenate(batches_priv),
        "rollout_ids": np.concatenate(ids),
        "leakage_ok": True,
    }


def mse_pair(full_pub, full_priv, grads_pub, grads_priv, ids) -> tuple[np.ndarray, np.ndarray]:
    mse_pub = np.empty(len(full_pub), np.float64)
    mse_priv = np.empty(len(full_priv), np.float64)
    for r in range(len(full_pub)):
        mse_pub[r] = relative_mse(grads_pub[ids == r], rollout_reference(full_pub, r))
        mse_priv[r] = relative_mse(grads_priv[ids == r], rollout_reference(full_priv, r))
    return mse_pub, mse_priv


def _refuse_gpu(name: str) -> bool:
    import re
    return re.search(r"\bA[34]0\b", name or "") is not None


def gpu_name() -> str:
    import torch
    if not torch.cuda.is_available():
        return ""
    return torch.cuda.get_device_name(0)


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


def compare_teams(seed: int, js_dir: str) -> None:
    import tempfile
    from porygon.fastenv import DONE, FastEnv
    with tempfile.TemporaryDirectory() as tmp:
        dump = str(Path(tmp) / "d-{w}.jsonl")
        env = FastEnv(
            "gen9randombattle", n_workers=1, battles_per_worker=1, seed=int(seed),
            encoder="v2", shaping=(0.0, 0.0, 0.0), max_turns=400, dump_states=dump,
        )
        try:
            batch = env.reset()
            finished = 0
            for _ in range(1600):
                if (batch.flags & DONE).any():
                    finished += 1
                    if finished >= 2:
                        break
                rows = np.flatnonzero(batch.needs_action)
                if len(rows) == 0:
                    raise RuntimeError("team check had no decision")
                acts = batch.mask[rows].argmax(axis=1).astype(np.int64)
                batch = env.step(acts)
            else:
                raise RuntimeError("team check did not finish two games")
        finally:
            env.close()
        dump_path = str(Path(tmp) / "d-0.jsonl")
        proc = subprocess.run(
            ["node", str(HERE / "k4_teams.js"), "--from-dump", dump_path],
            check=False, capture_output=True, text=True,
            env={**os.environ, "K4_JS": js_dir},
        )
        if proc.returncode != 0:
            raise RuntimeError(f"dump teams failed: {proc.stderr[-400:]}")
        dumped = [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]
        client = TeamClient(js_dir)
        try:
            made = [client.both(int(seed) * 1000, k) for k in range(2)]
        finally:
            client.close()
    if dumped[:2] != made:
        raise RuntimeError("regenerated teams do not match the simulator")


def self_check(args) -> int:
    import torch
    name = gpu_name()
    if not torch.cuda.is_available() or _refuse_gpu(name):
        print(f"self-check refusing {name or 'cpu'}", flush=True)
        return 1
    if file_md5(Path(args.ckpt)) != CKPT_MD5:
        print("self-check checkpoint md5", flush=True)
        return 1
    js = os.environ.get("K4_JS", "")
    if not js:
        print("self-check K4_JS", flush=True)
        return 1
    try:
        compare_teams(SEED, js)
    except Exception:
        traceback.print_exc()
        return 1
    net = load_net(Path(args.ckpt), "cuda")
    if any(p.requires_grad for p in net.parameters()):
        print("self-check trunk grad", flush=True)
        return 1
    print("OK", flush=True)
    return 0


def _jsonify(x):
    if isinstance(x, dict):
        return {str(k): _jsonify(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonify(v) for v in x]
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def _write_verdict(out: Path, body: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    metrics = {k: v for k, v in body.items() if k not in ("grads_pub", "grads_priv")}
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


def _fail(out: Path, reason: str) -> int:
    _write_verdict(out, {"decision": "FAILED", "reasons": [reason], "summary": ""})
    print(f"DECISION: FAILED\n{reason}", flush=True)
    return 0


def run_measurement(args, official: bool) -> dict:
    import shutil
    import torch
    from k4_heads import fresh_heads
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
    js = os.environ.get("K4_JS", "")
    if not js:
        raise RuntimeError("K4_JS is unset")
    sizes = embed_sizes()
    compare_teams(int(args.seed), js)
    print("teams match the simulator", flush=True)
    net = load_net(ckpt, device)
    own = bool(getattr(net, "own_tera_visible", False))
    print(f"device {device} gpu {name or 'none'} own_tera {own}", flush=True)
    teams = TeamClient(js)
    try:
        got = collect_fit(
            net, device, args.out, args.seed, args.workers, args.battles, own,
            args.train_rows, TRAIN_BATTLES_MIN if official else 1,
            TEST_BATTLES_MIN if official else 1, TOTAL_ROW_CAP if official else 200_000,
            1.0, teams, sizes,
        )
        leak = audit_split(got["train"].ids, got["test"].ids)
        if leak:
            raise RuntimeError(leak)
        pub, priv = fresh_heads(D_MODEL, VALUE_HIDDEN, sizes, args.seed)
        train_heads(net, pub, priv, got["train"].open_memmap(), args.batch, args.epochs, args.seed, device)
        torch.save({
            "d": D_MODEL, "vh": VALUE_HIDDEN, "seed": int(args.seed), "sizes": sizes,
            "pub": pub.state_dict(), "priv": priv.state_dict(), "own_tera_visible": own,
        }, args.out / "heads.pt")
        grads = run_gradients(
            net, pub, priv, device, teams, sizes, own, args.workers,
            args.rollouts, args.rollout_n, GRAD_SEED0, GRAD_BATCH if official else min(128, args.rollout_n),
            GRAD_EPOCHS if official else 1,
        )
    finally:
        teams.close()
    mse_pub, mse_priv = mse_pair(
        grads["full_pub"], grads["full_priv"], grads["grads_pub"], grads["grads_priv"], grads["rollout_ids"],
    )
    return {
        "n_train": got["train"].n,
        "n_train_battles": got["train"].n_battles,
        "n_test": got["test"].n,
        "n_test_battles": got["test"].n_battles,
        "n_games": got["n_games"],
        "n_errors": got["n_errors"],
        "n_empty": got["n_empty"],
        "n_rollouts": int(args.rollouts),
        "leakage_ok": True,
        "mse_pub": mse_pub,
        "mse_priv": mse_priv,
        "grads_pub": grads["grads_pub"],
        "grads_priv": grads["grads_priv"],
        "rollout_ids": grads["rollout_ids"],
        "gpu": name,
        "device": device,
    }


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
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--battles", type=int, default=BATTLES)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--rollouts", type=int, default=N_ROLLOUTS)
    ap.add_argument("--rollout-n", type=int, default=ROLLOUT_N)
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
        args.train_rows = 256
        args.epochs = 1
        args.batch = 64
        args.workers = 1
        args.battles = 1
        args.rollouts = 2
        args.rollout_n = 128
        args.seed = SEED
    if args.official:
        if (args.out / "VERDICT.txt").is_file() and (args.out / "VERDICT.txt").stat().st_size > 0:
            print("result already present", flush=True)
            return 0
        reason = official_config({
            "seed": args.seed, "train_rows": args.train_rows, "epochs": args.epochs,
            "batch": args.batch, "workers": args.workers, "battles": args.battles,
            "lr": args.lr, "rollouts": args.rollouts, "rollout_n": args.rollout_n,
        })
        if reason:
            return _fail(args.out, reason)
        if args.ckpt != CKPT:
            return _fail(args.out, "checkpoint path")
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        measured = run_measurement(args, args.official)
    except Exception as e:
        traceback.print_exc()
        if args.official:
            return _fail(args.out, f"{type(e).__name__}: {e}")
        return 1
    if args.smoke:
        (args.out / "smoke.json").write_text(json.dumps({"rows": measured["n_train"], "rollouts": measured["n_rollouts"]}) + "\n")
        print("smoke done", flush=True)
        return 0
    decided = verdict(measured)
    body = {
        "decision": decided["decision"],
        "reasons": decided.get("reasons", []),
        "summary": decided.get("summary", ""),
        "n_train": measured["n_train"],
        "n_test": measured["n_test"],
        "n_train_battles": measured["n_train_battles"],
        "n_test_battles": measured["n_test_battles"],
        "n_games": measured["n_games"],
        "n_errors": measured["n_errors"],
        "n_empty": measured["n_empty"],
        "n_rollouts": measured["n_rollouts"],
        "mse_pub": measured["mse_pub"].tolist(),
        "mse_priv": measured["mse_priv"].tolist(),
        "mse_reduction": decided.get("mse_reduction"),
        "mse_lo": decided.get("mse_lo"),
        "mse_hi": decided.get("mse_hi"),
        "coh_pub": decided.get("coh_pub"),
        "coh_priv": decided.get("coh_priv"),
        "coh_lift": decided.get("coh_lift"),
        "coh_lo": decided.get("coh_lo"),
        "coh_hi": decided.get("coh_hi"),
        "gpu": measured["gpu"],
        "device": measured["device"],
        "wall_s": round(time.time() - t0, 1),
        "boot_reps": BOOT_REPS,
    }
    _write_verdict(args.out, body)
    print(f"DECISION: {decided['decision']}", flush=True)
    if decided.get("summary"):
        print(decided["summary"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
