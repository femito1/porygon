"""K1 incumbent audit: does lookahead2's reply move when our unrevealed bench sets change?

No repaired search. Replays logged gen9 positions, solves the production one-ply Bayesian
game with the cd@2030 leaf, then solves it again under eight resamples of mutable bench sets.

Bugs closed against earlier attempts:
1. Engine mon ids are uppercase; inference.library keys are lowercase. Sampling must norm().
2. poke-engine State/Side are immutable from Python: pokemon[i]=x is a silent no-op. Rebuild
   Side and State, then to_string(). Only mutate slots in the replacement plan; base worlds
   keep the original state_str (no identity rebuild).
3. Smoke must refuse a run that cannot mutate at least one bench set.
4. Base and alt Bayesian games must use the SAME world indices. Independent per-side drops
   mis-pair y_k. Expand all worlds, keep Nones, intersect survivors, then solve_bayes on that
   matched set with production world_matrix (single leaf pass — no second score / combine drop).
5. pair_tv aligns opponent mixtures by option name, not list order.
6. Library lookup uses set_species (cosmetic formes share a library key), but make_mon keeps
   the engine forme id (mimikyubusted, palafinhero, …). Replacing with the library base id
   broke switch action() against convert.switch_ids and violated "species stay".
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from decide import pair_tv, verdict

N_DECISIONS = 400
N_PERMS = 8
WORLDS = 8
SEED = 8281206  # r6: score each record id once (r5 double-counted ids in both shards)


def _clone(conv, state_str: str):
    c = type(conv).__new__(type(conv))
    c.state_str = state_str
    c.switch_ids = list(conv.switch_ids)
    c.move_ids = list(conv.move_ids)
    return c


def _norm_id(s: str) -> str:
    """Same rule as inference.norm, without importing poke-env."""
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _kept_pp(moves, move_id: str) -> int:
    """PP if this mon already has the move; 16 if the replacement move is new.

    16 is search.opp_mon's default for a move the mon has not revealed. Bench mons are not
    choice-locked, so the move is not disabled.
    """
    want = _norm_id(move_id)
    for mv in moves:
        if _norm_id(getattr(mv, "id", mv)) == want:
            return int(getattr(mv, "pp", 16))
    return 16


def _fp(moves, ability: str, item: str, tera: str) -> tuple:
    """Order-insensitive set fingerprint, all lowercased."""
    from porygon import inference
    mv = frozenset(inference.norm(m) for m in moves)
    it = inference.norm(item or "")
    if it in ("none", "unknownitem", ""):
        it = ""
    return (mv, inference.norm(ability or ""), it, inference.norm(tera or ""))


def _engine_fp(mon) -> tuple:
    moves = [getattr(mv, "id", str(mv)) for mv in mon.moves]
    return _fp(moves, str(mon.ability), str(mon.item), str(getattr(mon, "tera_type", "") or ""))


def _set_fp(s) -> tuple:
    return _fp(s.moves, s.ability, s.item or "", s.tera or "")


def mutable_bench(conv) -> list[tuple[int, str, list]]:
    """(slot, species, candidate Sets that differ from the engine mon's current fingerprint)."""
    import poke_engine as pe
    from porygon import inference
    st = pe.State.from_string(conv.state_str)
    side = st.side_one
    active = int(side.active_index)
    out = []
    for i, mon in enumerate(list(side.pokemon)):
        if i == active or int(mon.hp) <= 0:
            continue
        species = inference.set_species(inference.norm(str(mon.id)))
        if not species or species in ("none", "fainted"):
            continue
        _level, cands, _w = inference.posterior(species, None)
        if not cands:
            continue
        cur = _engine_fp(mon)
        others = [s for s in cands if _set_fp(s) != cur]
        if others:
            out.append((i, species, others))
    return out


def _mon_from_set(mon, species: str, s):
    """Build a replacement engine Pokemon keeping forme id / level / HP fraction / status.

    `species` is the library key from set_species (may be a base forme). The engine id kept on
    the Pokemon is the mon's current forme (normed), so switch_ids from convert still match
    MCTS `switch <id>` choices and PREREG "species stay" includes cosmetic/battle formes.
    """
    from porygon import inference
    from porygon import search as S
    engine_id = inference.norm(str(mon.id))
    level = int(mon.level)
    # Forme-accurate base stats/types when the dex has the forme; else library species.
    try:
        stats = inference.stats(engine_id, level, s.evs, s.ivs)
        types = inference.dex_types(engine_id)
    except Exception:
        stats = inference.stats(species, level, s.evs, s.ivs)
        types = inference.dex_types(species)
    maxhp = int(stats["hp"])
    frac = float(mon.hp) / float(mon.maxhp) if int(mon.maxhp) else 1.0
    hp = 0 if frac <= 0 else max(1, int(round(frac * maxhp)))
    moves = [(_norm_id(m), _kept_pp(mon.moves, m), False) for m in list(s.moves)[:4]]
    status = str(getattr(mon, "status", "none")).split(".")[-1].lower()
    if status in ("", "none", "nonestatus"):
        status = "none"
    return S.make_mon(
        engine_id, level, types, hp, maxhp,
        {k: int(stats[k]) for k in ("atk", "def", "spa", "spd", "spe")},
        s.ability or "none", s.item or "none", moves, status,
        int(getattr(mon, "sleep_turns", 0)), int(getattr(mon, "rest_turns", 0)),
        float(getattr(mon, "weight_kg", 50.0)), s.tera or "typeless", False,
    )


def _plan(conv, rng) -> tuple[dict, int]:
    """Index -> replacement engine mon. Only slots with a different library set are touched."""
    import poke_engine as pe
    slots = mutable_bench(conv)
    if not slots:
        return {}, 0
    st = pe.State.from_string(conv.state_str)
    repl = {}
    for i, species, others in slots:
        s = rng.choices(others, [max(1, x.n) for x in others])[0]
        repl[i] = _mon_from_set(st.side_one.pokemon[i], species, s)
    return repl, len(repl)


def _apply(conv, repl: dict):
    """Rebuild Side/State. In-place pokemon[i]=x is a silent no-op in poke-engine.

    Base path passes repl={}: returns the same conv object unchanged so boosts/volatiles on
    the live state are not rebuilt through make_mon.
    """
    if not repl:
        return conv
    import poke_engine as pe
    st = pe.State.from_string(conv.state_str)
    s1 = st.side_one
    mons = list(s1.pokemon)
    for i, mon in repl.items():
        mons[i] = mon
    vsd = s1.volatile_status_durations
    new_side = pe.Side(
        pokemon=mons,
        active_index=str(s1.active_index),
        side_conditions=s1.side_conditions,
        volatile_statuses=set(s1.volatile_statuses),
        volatile_status_durations=pe.VolatileStatusDurations(
            yawn=int(getattr(vsd, "yawn", 0) or 0),
            taunt=int(getattr(vsd, "taunt", 0) or 0),
            encore=int(getattr(vsd, "encore", 0) or 0),
            confusion=int(getattr(vsd, "confusion", 0) or 0),
            lockedmove=int(getattr(vsd, "lockedmove", 0) or 0),
            slowstart=int(getattr(vsd, "slowstart", 0) or 0),
        ),
        wish=(int(s1.wish[0]), int(s1.wish[1])),
        future_sight=(int(s1.future_sight[0]), str(s1.future_sight[1])),
        substitute_health=int(s1.substitute_health),
        attack_boost=int(s1.attack_boost), defense_boost=int(s1.defense_boost),
        special_attack_boost=int(s1.special_attack_boost),
        special_defense_boost=int(s1.special_defense_boost),
        speed_boost=int(s1.speed_boost), accuracy_boost=int(s1.accuracy_boost),
        evasion_boost=int(s1.evasion_boost),
        last_used_move=str(s1.last_used_move),
        force_switch=bool(s1.force_switch), force_trapped=bool(s1.force_trapped),
        slow_uturn_move=bool(getattr(s1, "slow_uturn_move", False)),
        baton_passing=bool(getattr(s1, "baton_passing", False)),
        shed_tailing=bool(getattr(s1, "shed_tailing", False)),
        switch_out_move_second_saved_move=str(getattr(s1, "switch_out_move_second_saved_move", "NONE")),
    )
    new = pe.State(
        side_one=new_side, side_two=st.side_two,
        weather=st.weather, weather_turns_remaining=int(st.weather_turns_remaining),
        terrain=st.terrain, terrain_turns_remaining=int(st.terrain_turns_remaining),
        trick_room=bool(st.trick_room), trick_room_turns_remaining=int(st.trick_room_turns_remaining),
    )
    out = _clone(conv, new.to_string())
    if out.state_str == conv.state_str:
        raise RuntimeError("bench replacement did not change state_str (immutable-assign bug)")
    return out


def claim_record(seen: set, rec_id: str) -> bool:
    """True the first time `rec_id` is offered. A later copy of the same battle is skipped.

    The two record shards contain the same ids. Scoring both would give those battles four
    decisions instead of the pre-registered two.
    """
    if rec_id in seen:
        return False
    seen.add(rec_id)
    return True


def kept_cols(cells, cols) -> list:
    """Column names kept by world_matrix (drop columns that failed for every row)."""
    return [name for j, name in enumerate(cols) if any(row[j] is not None for row in cells)]


def match_indices(base_ws: list, alt_ws: list) -> list[int]:
    """World indices expanded on both sides. Pure helper for tests."""
    assert len(base_ws) == len(alt_ws)
    return [i for i in range(len(base_ws)) if base_ws[i] is not None and alt_ws[i] is not None]


async def expand_keep(pool, LA, root, legal, convs) -> list:
    """Expand every world; preserve index alignment with None for failures."""
    res = await asyncio.gather(
        *(pool.expand({"root": root, "conv": c, "legal": legal, "min_prob": 0.0}) for c in convs),
        return_exceptions=True,
    )
    out = []
    for r in res:
        if isinstance(r, BaseException):
            out.append(None)
            continue
        n_cells = sum(len(row) for row in r["cells"])
        if not r["rows"] or not r["cols"] or (n_cells and r["errors"] / n_cells > LA.ERROR_SHARE_MAX):
            out.append(None)
            continue
        out.append(r)
    return out


def payoff_mats(worlds: list, values: np.ndarray, LA) -> list:
    """Per world: (rows, M, cols) or None. Same drop rule as lookahead2.combine's world_matrix step.

    leaf_score concatenates only worlds with obs. expand_world sets obs to None iff n_leaves == 0.
    A mismatch raises: dropping the world would still leave its leaves in the value stack and shift
    every later payoff. world_matrix ValueError still drops that world, as combine does.
    """
    out, offset = [], 0
    for w in worlds:
        obs, n_leaves = w["obs"], w["n_leaves"]
        if obs is None:
            if n_leaves != 0:
                raise RuntimeError(f"obs is None but n_leaves={n_leaves}")
        else:
            n_obs = len(next(iter(obs.values())))
            if n_obs != n_leaves:
                raise RuntimeError(f"obs rows {n_obs} != n_leaves {n_leaves}")
        try:
            M, _bad = LA.world_matrix(w["cells"], values, offset)
            names = kept_cols(w["cells"], w["cols"])
            if M.shape[1] != len(names):
                out.append(None)
            else:
                out.append((w["rows"], M, names))
        except ValueError:
            out.append(None)
        offset += w["n_leaves"]
    return out


def bayes_on(mats: list, LA):
    """Production combine's row-intersect + solve_bayes. mats: list of (rows, M, cols)."""
    common = [a for a in mats[0][0] if all(a in r for r, _M, _c in mats[1:])]
    if not common:
        raise RuntimeError("no common action across matched worlds")
    sub = [M[[r.index(a) for a in common]] for r, M, _c in mats]
    return common, LA.solve_bayes(sub)


async def leaf_score(LA, leaf, worlds: list) -> np.ndarray:
    stacked = [w["obs"] for w in worlds if w["obs"] is not None]
    if not stacked:
        return np.zeros(0)
    values, _t = await asyncio.to_thread(LA.leaf_values, leaf, stacked)
    return values


async def solve_matched(leaf, LA, base_ws: list, alt_ws: list) -> dict:
    """Solve both Bayesian games on the intersection of surviving world indices.

    One leaf pass per side. Pair y_k by matched index. No independent combine() drops.
    """
    both = match_indices(base_ws, alt_ws)
    if len(both) < 2:
        raise RuntimeError(f"only {len(both)} worlds expanded on both sides")
    b_ok = [base_ws[i] for i in both]
    a_ok = [alt_ws[i] for i in both]
    bv = await leaf_score(LA, leaf, b_ok)
    av = await leaf_score(LA, leaf, a_ok)
    bm = payoff_mats(b_ok, bv, LA)
    am = payoff_mats(a_ok, av, LA)
    matched = [i for i in range(len(bm)) if bm[i] is not None and am[i] is not None]
    if len(matched) < 2:
        raise RuntimeError(f"only {len(matched)} worlds had matrices on both sides")
    b_mats = [bm[i] for i in matched]
    a_mats = [am[i] for i in matched]
    brows, bsol = bayes_on(b_mats, LA)
    arows, asol = bayes_on(a_mats, LA)
    if len(bsol.ys) != len(asol.ys) or len(bsol.ys) != len(b_mats):
        raise RuntimeError("ys length mismatch after matched solve")
    tvs = [
        pair_tv(asol.ys[j], bsol.ys[j], a_mats[j][2], b_mats[j][2])
        for j in range(len(b_mats))
    ]
    tv = float(np.mean(tvs)) if tvs else 1.0
    b_act = brows[int(np.argmax(bsol.x))]
    a_act = arows[int(np.argmax(asol.x))]
    return {
        "tv": tv,
        "flip": bool(a_act != b_act),
        "n_matched": len(b_mats),
        "b_act": b_act,
        "a_act": a_act,
    }


async def amain() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--records", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--decisions", type=int, default=N_DECISIONS)
    ap.add_argument("--perms", type=int, default=N_PERMS)
    ap.add_argument("--worlds", type=int, default=WORLDS)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--official", action="store_true")
    p = ap.parse_args()
    if p.official and (p.decisions != N_DECISIONS or p.perms != N_PERMS or p.worlds != WORLDS or p.seed != SEED):
        _write(p.out, {"decision": "FAILED",
                       "reasons": ["official arguments differ from the pre-registration"]})
        return 0
    scripts = os.environ["K1_FASTENV_SCRIPTS"]
    sys.path.insert(0, scripts)
    import netsearch_study as ST
    NS, S, R = ST.setup("gen9randombattle")
    from porygon import lookahead2 as LA
    from porygon import v3leaf as L
    import torch
    torch.set_num_threads(1)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    # Word boundary: refuse A30/A40, not A3000/A4000.
    if p.official and re.search(r"\bA[34]0\b", gpu):
        _write(p.out, {"decision": "FAILED", "reasons": [f"refusing to run on {gpu}"]})
        return 0
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = ST.load_net(p.ckpt, device)
    pool = LA.LookaheadPool(p.workers)
    recs = ST.records([p.records], "6771931", p.seed)
    rows, errors, first_err = [], 0, ""
    skipped_immutable = 0
    skipped_duplicate = 0
    seen_ids: set[str] = set()
    t0 = time.time()
    try:
        for rec in recs:
            if len(rows) >= p.decisions:
                break
            if not claim_record(seen_ids, rec["id"]):
                skipped_duplicate += 1
                continue
            targets = ST.targets(rec, 2, p.seed)
            async for d, battle, first, _logged in ST.replay_targets(rec, R, NS, 9, targets):
                if len(rows) >= p.decisions:
                    break
                _probs, mask, _win = NS.net_forward(net, battle)
                if int(mask.sum()) < 2:
                    continue
                tag = f"{rec['id']}:{d.msg}"
                try:
                    hist = S.History(battle)
                    base_rng = random.Random(f"{p.seed}:{tag}:base")
                    convs = [S.convert(battle, base_rng, first, hist) for _ in range(p.worlds)]
                    slots = mutable_bench(convs[0])
                    if not slots:
                        skipped_immutable += 1
                        continue
                    root = L.LeafRoot(battle, first)
                    legal = mask > 0
                    base_ws = await expand_keep(pool, LA, root, legal, convs)
                    if sum(w is not None for w in base_ws) < 2:
                        raise RuntimeError("fewer than 2 base worlds expanded")
                    tvs, flips, n_matched_list = [], [], []
                    n_private = len(slots)
                    import poke_engine as pe
                    for k in range(p.perms):
                        prng = random.Random(f"{p.seed}:{tag}:perm:{k}")
                        # Draw sets once; rebuild Pokemon objects per world from that world's own mons
                        # (our side is identical across worlds, but do not share engine object refs).
                        picks = []
                        for i, species, others in slots:
                            s = prng.choices(others, [max(1, x.n) for x in others])[0]
                            picks.append((i, species, s))
                        if len(picks) != n_private:
                            raise RuntimeError(f"drew {len(picks)} sets, mutable {n_private}")
                        alts = []
                        for c in convs:
                            st = pe.State.from_string(c.state_str)
                            repl = {
                                i: _mon_from_set(st.side_one.pokemon[i], species, s)
                                for i, species, s in picks
                            }
                            alts.append(_apply(c, repl))
                        alt_ws = await expand_keep(pool, LA, root, legal, alts)
                        got = await solve_matched(net, LA, base_ws, alt_ws)
                        tvs.append(got["tv"])
                        flips.append(got["flip"])
                        n_matched_list.append(got["n_matched"])
                    rows.append({
                        "id": tag,
                        "tv": float(np.mean(tvs)),
                        "flip": bool(any(flips)),
                        "n_private": int(n_private),
                        "n_matched": int(min(n_matched_list)),
                    })
                    print(
                        f"scored {len(rows)} private={n_private} matched>={min(n_matched_list)} "
                        f"tv={np.mean(tvs):.4f} flip={any(flips)}",
                        flush=True,
                    )
                except Exception as e:
                    errors += 1
                    if not first_err:
                        first_err = f"{type(e).__name__}: {e}"
                    print(f"error {errors}: {type(e).__name__}: {e}", flush=True)
                    if errors >= 10 and errors / max(1, errors + len(rows)) > 0.5:
                        raise RuntimeError(first_err) from e
    finally:
        await pool.close()
    body = {
        "rows": rows, "errors": errors, "first_error": first_err,
        "skipped_immutable": skipped_immutable, "skipped_duplicate": skipped_duplicate,
        "wall_s": round(time.time() - t0, 1),
        "device": device,
    }
    if not p.official:
        p.out.mkdir(parents=True, exist_ok=True)
        smoke = {
            "scored": len(rows), "errors": errors, "first_error": first_err,
            "n_private": int(rows[0]["n_private"]) if rows else 0,
            "n_matched": int(rows[0]["n_matched"]) if rows else 0,
            "tv": float(rows[0]["tv"]) if rows else None,
            "skipped_immutable": skipped_immutable, "wall_s": body["wall_s"],
        }
        (p.out / "smoke.json").write_text(json.dumps(smoke, indent=1))
        print(f"smoke {smoke}", flush=True)
        if not rows or errors or rows[0]["n_private"] < 1 or rows[0]["n_matched"] < 2:
            return 1
        return 0
    decided = verdict(rows, errors)
    body.update(decided)
    _write(p.out, body)
    print(f"DECISION: {decided['decision']}", flush=True)
    for line in decided["reasons"]:
        print(line, flush=True)
    return 0


def _write(out: Path, body: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "metrics.json.tmp"
    tmp.write_text(json.dumps({k: v for k, v in body.items() if k != "rows"}, indent=1))
    os.replace(tmp, out / "metrics.json")
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in body.get("rows", [])))
    lines = [f"DECISION: {body['decision']}", *body.get("reasons", [])]
    v = out / "VERDICT.txt.tmp"
    v.write_text("\n".join(lines) + "\n")
    os.replace(v, out / "VERDICT.txt")


if __name__ == "__main__":
    sys.exit(asyncio.run(amain()))
