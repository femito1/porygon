"""K1 repair Stage 0 runner. Rules: K1-REPAIR-PREREG.md.

Does not modify lookahead2. The repaired reply is built beside it.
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
from decide import pair_tv
from k1_public import (
    belief_move_ids, candidate_sets, draw_one_team, fingerprint, force_trapped_for, norm_id,
    obs_token, patch_own_slot, public_slots, scaled_hp, score_revealed, set_rows, wish_heal,
)
from repair_decide import (
    aligned_tv, ece, fingerprint_mass, invariant_verdict, joint_verdict, mix_ys, mode_call,
    nll, posterior_verdict,
)

N_INV = 400
N_PERMS = 8
WORLDS = 8
N_BELIEFS = 4
INV_PER = 2
N_POST = 2000
POST_PER = 6
SEED = 8281207
POST_SEED = 8281208
SOLVE_ITERS = 1000


def _clone(conv, state_str: str, move_ids: list[str]):
    c = type(conv).__new__(type(conv))
    c.state_str = state_str
    c.switch_ids = list(conv.switch_ids)
    c.move_ids = list(move_ids)
    return c


def _stat_row(engine_id: str, species: str, level: int, s) -> list[float]:
    from porygon import inference
    try:
        stats = inference.stats(engine_id, level, s.evs, s.ivs)
    except Exception:
        stats = inference.stats(species, level, s.evs, s.ivs)
    return [float(stats[k]) for k in ("hp", "atk", "def", "spa", "spd", "spe")]


def _encode_hypothesis(s, species: str, level: int, engine_id: str):
    from porygon.v2.encoder import move_type_of, vid
    from porygon.v2.spec import TYPE_ID
    moves = belief_move_ids(s.moves)
    stats = _stat_row(engine_id, species, level, s)
    it = norm_id(s.item or "")
    if it in ("", "none", "unknownitem"):
        item_vid, item_none = vid("items", ""), 1.0
    else:
        item_vid, item_none = vid("items", it), 0.0
    ab = norm_id(s.ability or "")
    ability_vid = vid("abilities", None if ab in ("", "none") else ab)
    te = norm_id(s.tera or "")
    return {
        "moves": moves,
        "move_ids": [vid("moves", m) for m in moves],
        "move_types": [move_type_of(9, m) for m in moves],
        "ability": ability_vid,
        "item": item_vid,
        "item_none": item_none,
        "tera": TYPE_ID.get(te, 0),
        "stats": stats,
    }


def _cols() -> dict:
    from porygon.v2.encoder import COL
    return {k: COL[k] for k in ("item_known", "item_none", "ability_known", "n_moves_known")}


def _clone_root(root):
    import copy
    r = copy.copy(root)
    r.obs = {k: v.copy() for k, v in root.obs.items()}
    r.own_max_pp = [list(row) for row in root.own_max_pp]
    return r


def censored_root(root, conv, slots, team, phys: list[dict]):
    """Copy the root observation and write each hypothesis over our set features.

    Forme id and level come from `phys`, not from `conv` (the conv may be a bench replacement).
    """
    import poke_engine as pe
    r = _clone_root(root)
    st = pe.State.from_string(conv.state_str)
    mons = list(st.side_one.pokemon)
    if len(mons) != len(phys) or len(mons) < len(slots) or len(team) != len(slots):
        raise RuntimeError(f"team {len(team)} slots {len(slots)} engine {len(mons)} physical {len(phys)}")
    if any(slot.index >= len(r.own_max_pp) or slot.index >= len(phys) for slot in slots):
        raise RuntimeError("observation slots and engine team differ in length")
    cols = _cols()
    for slot, s in zip(slots, team):
        src = phys[slot.index]
        enc = _encode_hypothesis(s, slot.species, int(src["level"]), src["id"])
        patch_own_slot(
            r.obs, slot.index, cols,
            move_ids=enc["move_ids"], move_types=enc["move_types"],
            ability=enc["ability"], item=enc["item"], item_none=enc["item_none"],
            tera=enc["tera"], stats=enc["stats"],
        )
        r.own_max_pp[slot.index] = [16] * len(enc["moves"])
    return r


def physical_of(engine_mon) -> dict:
    """Public physical fields, copied before a bench replacement is built."""
    from porygon import inference
    status = str(getattr(engine_mon, "status", "none")).split(".")[-1].lower()
    if status in ("", "none", "nonestatus"):
        status = "none"
    return {
        "id": inference.norm(str(engine_mon.id)),
        "level": int(engine_mon.level),
        "hp": int(engine_mon.hp),
        "maxhp": int(engine_mon.maxhp),
        "terastallized": bool(getattr(engine_mon, "terastallized", False)),
        "status": status,
        "sleep_turns": int(getattr(engine_mon, "sleep_turns", 0)),
        "rest_turns": int(getattr(engine_mon, "rest_turns", 0)),
        "weight_kg": float(getattr(engine_mon, "weight_kg", 50.0)),
    }


def team_physical(conv) -> list[dict]:
    import poke_engine as pe
    st = pe.State.from_string(conv.state_str)
    return [physical_of(mon) for mon in st.side_one.pokemon]


def belief_pokemon(species: str, s, phys: dict):
    """Engine mon for one hypothesis. PP is 16. Moves come from the set.

    HP fraction and the terastallized flag come from `phys`, the mon before any bench replacement.
    """
    from porygon import inference
    from porygon import search as S
    engine_id = phys["id"]
    level = int(phys["level"])
    try:
        stats = inference.stats(engine_id, level, s.evs, s.ivs)
        types = inference.dex_types(engine_id)
    except Exception:
        stats = inference.stats(species, level, s.evs, s.ivs)
        types = inference.dex_types(species)
    maxhp = int(stats["hp"])
    frac = float(phys["hp"]) / float(phys["maxhp"]) if int(phys["maxhp"]) else 1.0
    hp = 0 if frac <= 0 else max(1, int(round(frac * maxhp)))
    moves = [(m, 16, False) for m in belief_move_ids(s.moves)]
    item = norm_id(s.item or "")
    if item in ("", "none", "unknownitem"):
        item = "none"
    return S.make_mon(
        engine_id, level, types, hp, maxhp,
        {k: int(stats[k]) for k in ("atk", "def", "spa", "spd", "spe")},
        s.ability or "none", item, moves, phys["status"],
        int(phys["sleep_turns"]), int(phys["rest_turns"]),
        float(phys["weight_kg"]), s.tera or "typeless", bool(phys["terastallized"]),
    )


def rebuild(conv, repl: dict, move_ids: list[str], wish: tuple[int, int], sub: int, force_trapped: bool):
    """New side_one. Wish, substitute HP, and force_trapped are the hypothesis values, not the request's."""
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
        wish=(int(wish[0]), int(wish[1])),
        future_sight=(int(s1.future_sight[0]), str(s1.future_sight[1])),
        substitute_health=int(sub),
        attack_boost=int(s1.attack_boost), defense_boost=int(s1.defense_boost),
        special_attack_boost=int(s1.special_attack_boost),
        special_defense_boost=int(s1.special_defense_boost),
        speed_boost=int(s1.speed_boost), accuracy_boost=int(s1.accuracy_boost),
        evasion_boost=int(s1.evasion_boost),
        last_used_move=str(s1.last_used_move),
        force_switch=bool(s1.force_switch), force_trapped=bool(force_trapped),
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
    return _clone(conv, new.to_string(), move_ids)


def public_trap_names(battle) -> set[str]:
    """Trap volatiles the log already put on our active. Not the request trapped bit."""
    mon = getattr(battle, "active_pokemon", None)
    if mon is None:
        return set()
    out = set()
    for effect in getattr(mon, "effects", {}):
        name = norm_id(getattr(effect, "name", effect))
        if name in ("trapped", "ingrain", "octolock", "noretreat"):
            out.add(name)
    return out


def materialize(conv, slots, team, phys: list[dict], traps: set[str]):
    """Rebuild living mons from `phys` and the hypothesis. `phys` is not read off `conv`.

    Returns the belief conversion and whether that active is trapped under the hypothesis.
    """
    import poke_engine as pe
    st = pe.State.from_string(conv.state_str)
    mons = list(st.side_one.pokemon)
    if len(phys) != len(mons) or len(team) != len(slots) or len(mons) < len(slots):
        raise RuntimeError(f"physical {len(phys)} slots {len(slots)} engine {len(mons)}")
    if any(slot.index >= len(phys) for slot in slots):
        raise RuntimeError("observation slots and engine team differ in length")
    repl = {}
    for slot, s in zip(slots, team):
        src = phys[slot.index]
        repl[slot.index] = belief_pokemon(slot.species, s, src)
    active = int(st.side_one.active_index)
    if active >= len(team):
        raise RuntimeError(f"active {active} outside team {len(team)}")
    src = phys[active]
    hyp = team[active]
    slot = next(s for s in slots if s.index == active)
    hyp_max = int(repl[active].maxhp) if active in repl else _hypothesis_maxhp(src, slot.species, hyp)
    true_max = int(src["maxhp"]) or 1
    wish0 = int(st.side_one.wish[0])
    wish = (wish0, wish_heal(wish0, hyp_max))
    sub = scaled_hp(int(st.side_one.substitute_health), true_max, hyp_max)
    if bool(src["terastallized"]):
        types = (norm_id(hyp.tera or ""),)
    elif active in repl:
        types = tuple(repl[active].types)
    else:
        types = ()
    opp = st.side_two.pokemon[int(st.side_two.active_index)]
    vols = set(traps) | {norm_id(v) for v in st.side_one.volatile_statuses}
    trapped = force_trapped_for(hyp.item or "", hyp.ability or "", types, str(opp.ability), vols)
    built = rebuild(
        conv, repl, belief_move_ids(team[active].moves), wish, sub, trapped,
    )
    return built, trapped


def _hypothesis_maxhp(src: dict, species: str, s) -> int:
    from porygon import inference
    level = int(src["level"])
    try:
        stats = inference.stats(src["id"], level, s.evs, s.ivs)
    except Exception:
        stats = inference.stats(species, level, s.evs, s.ivs)
    return int(stats["hp"])


def _request_tera(battle) -> dict[str, str]:
    side = (getattr(battle, "last_request", None) or {}).get("side") or {}
    return {p["ident"]: str(p.get("teraType") or "") for p in side.get("pokemon", []) if "ident" in p}


def _truth(mon, tera: str):
    return fingerprint(list(mon.moves)[:4], mon.ability or "", mon.item or "", tera)


def _permute(convs, picks):
    """r6 bench replacement. The repaired reply must not read this object's HP or tera flag."""
    import poke_engine as pe
    from k1_audit import _apply, _mon_from_set
    out = []
    for c in convs:
        st = pe.State.from_string(c.state_str)
        repl = {i: _mon_from_set(st.side_one.pokemon[i], species, s) for i, species, s in picks}
        out.append(_apply(c, repl))
    return out


def _picks(convs, rng):
    from k1_audit import mutable_bench
    import poke_engine as pe
    slots = mutable_bench(convs[0])
    if not slots:
        return [], 0
    st = pe.State.from_string(convs[0].state_str)
    picks = []
    for i, species, others in slots:
        s = rng.choices(others, [max(1, x.n) for x in others])[0]
        # Touch the engine mon so a missing slot fails here, not mid-rebuild.
        _ = st.side_one.pokemon[i]
        picks.append((i, species, s))
    return picks, len(slots)


async def _cached_world(pool, LA, leaf, root, legal, conv, cache):
    from k1_audit import expand_keep, leaf_score
    key = (conv.state_str, obs_token(root.obs), tuple(tuple(row) for row in root.own_max_pp))
    if key in cache:
        return key, cache[key]
    got = await expand_keep(pool, LA, root, legal, [conv])
    world = got[0]
    if world is None:
        pack = None
    else:
        vals = await leaf_score(LA, leaf, [world])
        pack = (world, vals)
    # Two worlds can miss the cache together. Keep the first stored result.
    return key, cache.setdefault(key, pack)



def _stamp_trap(rooted, trapped: bool) -> None:
    """Leaf trapped bit follows the hypothesis. maybe_trapped is 0 on a concrete world."""
    from porygon.v2.encoder import COL
    from porygon.v2.spec import FIELD_NUM
    bit = 1.0 if trapped else 0.0
    rooted.trapped = bit
    rooted.maybe_trapped = 0.0
    cols = {n: i for i, n in enumerate(FIELD_NUM)}
    rooted.obs["field_num"][cols["trapped"]] = bit
    rooted.obs["field_num"][cols["maybe_trapped"]] = 0.0
    rooted.obs["mon_num"][:, COL["trapped"]] = 0.0
    active = int(rooted.own_active)
    if 0 <= active < len(rooted.obs["mon_num"]):
        rooted.obs["mon_num"][active, COL["trapped"]] = bit


async def repaired_reply(pool, LA, leaf, battle, convs, slots, ev, root, legal, seed, tag, n_belief, cache, phys):
    """Marginal opponent reply. Draws depend on `seed` and `tag`, not on the bench inside `convs`.

    `phys` is the pre-permutation physical state of each world, one list of mons per world.
    """
    from k1_audit import payoff_mats
    rng = random.Random(f"{seed}:{tag}:belief")
    teams = [draw_one_team(slots, ev, rng) for _ in range(n_belief)]
    packages = []
    metas = []
    traps = public_trap_names(battle)
    for team in teams:
        built = []
        for i, c in enumerate(convs):
            conv, trapped = materialize(c, slots, team, phys[i], traps)
            rooted = censored_root(root, conv, slots, team, phys[i])
            _stamp_trap(rooted, trapped)
            built.append((rooted, conv))
        loaded = await asyncio.gather(*(
            _cached_world(pool, LA, leaf, rooted, legal, conv, cache) for rooted, conv in built
        ))
        packages.append([pack for _key, pack in loaded])
        metas.append([key for key, _pack in loaded])
    k = len(convs)
    usable = [i for i in range(k) if all(packages[z][i] is not None for z in range(n_belief))]
    kept_mats = [[] for _ in range(n_belief)]
    kept = []
    for i in usable:
        mats = []
        good = True
        for z in range(n_belief):
            world, vals = packages[z][i]
            try:
                mat = payoff_mats([world], vals, LA)[0]
            except ValueError:
                good = False
                break
            if mat is None:
                good = False
                break
            mats.append(mat)
        if not good:
            continue
        kept.append(i)
        for z in range(n_belief):
            kept_mats[z].append(mats[z])
    by_y, by_c = {}, {}
    if len(kept) >= 2:
        ys_z, cols_z = [], []
        for z in range(n_belief):
            _rows, sol = _solve(kept_mats[z], LA)
            ys_z.append(sol.ys)
            cols_z.append([m[2] for m in kept_mats[z]])
        for j, index in enumerate(kept):
            y, names = mix_ys([(ys_z[z][j], cols_z[z][j]) for z in range(n_belief)])
            by_y[index] = y
            by_c[index] = names
    return {"by_index": by_y, "cols": by_c, "n_matched": len(kept), "metas": metas}


def _solve(mats, LA):
    """Row-intersect plus production solve_bayes at the pre-registered iteration count."""
    common = [a for a in mats[0][0] if all(a in r for r, _M, _c in mats[1:])]
    if not common:
        raise RuntimeError("no common action across matched worlds")
    sub = [M[[r.index(a) for a in common]] for r, M, _c in mats]
    return common, LA.solve_bayes(sub, iters=SOLVE_ITERS)


def _meta_diffs(a, b) -> int:
    if len(a) != len(b):
        return 1
    n = 0
    for row_a, row_b in zip(a, b):
        if len(row_a) != len(row_b):
            n += 1
            continue
        n += sum(x != y for x, y in zip(row_a, row_b))
    return n


async def self_check(args) -> int:
    """One real battle: a bench permutation does not change the belief state or the censored observation."""
    import poke_engine as pe
    from k1_audit import mutable_bench
    scripts = os.environ["K1_FASTENV_SCRIPTS"]
    sys.path.insert(0, scripts)
    import netsearch_study as ST
    # setup attaches netv2's porygon.v2. v3leaf imports that package, so it cannot be imported first.
    NS, S, R = ST.setup("gen9randombattle")
    from porygon import v3leaf as L
    recs = ST.records([args.records], "6771931", SEED)
    checked = 0
    for rec in recs[:30]:
        chosen = ST.targets(rec, 2, SEED)
        async for d, battle, first, _logged in ST.replay_targets(rec, R, NS, 9, chosen):
            hist = S.History(battle)
            convs = [S.convert(battle, random.Random(0), first, hist) for _ in range(2)]
            bench = mutable_bench(convs[0])
            if not bench:
                continue
            slots = public_slots(battle)
            from porygon import inference
            ev = inference.evidence(battle._replay_data, battle.player_role or "p1")
            team = draw_one_team(slots, ev, random.Random(1))
            # Force a bench hypothesis whose moves are not the engine mon's moves.
            i, _species, others = bench[0]
            if i >= len(team):
                continue
            team[i] = others[0]
            root = L.LeafRoot(battle, first)
            picks, n = _picks(convs, random.Random(2))
            assert n >= 1 and picks
            phys = [team_physical(c) for c in convs]
            alts = _permute(convs, picks)
            for c, alt, row in zip(convs, alts, phys):
                assert alt.state_str != c.state_str, "permutation did not change the bench"
                traps = public_trap_names(battle)
                b_conv, b_trap = materialize(c, slots, team, row, traps)
                a_conv, a_trap = materialize(alt, slots, team, row, traps)
                assert b_trap == a_trap
                assert b_conv.state_str == a_conv.state_str, "belief state changed with the hidden bench"
                b_root = censored_root(root, c, slots, team, row)
                a_root = censored_root(root, alt, slots, team, row)
                assert obs_token(b_root.obs) == obs_token(a_root.obs), "censored observation changed"
                assert b_root.own_max_pp == a_root.own_max_pp
                st = pe.State.from_string(b_conv.state_str)
                enc_moves = belief_move_ids(team[i].moves)
                got = [norm_id(mv.id) for mv in st.side_one.pokemon[i].moves]
                assert got == enc_moves, (got, enc_moves)
                from porygon.v2.encoder import vid
                expect = [int(vid("moves", m)) for m in enc_moves]
                wrote = [int(x) for x in b_root.obs["moves"][i, :len(enc_moves)]]
                assert wrote == expect
                true_fp = _truth(list(battle.team.values())[i], _request_tera(battle).get(list(battle.team)[i], ""))
                hypo_fp = fingerprint(team[i].moves, team[i].ability or "", team[i].item or "", team[i].tera or "")
                if hypo_fp != true_fp:
                    assert obs_token(b_root.obs) != obs_token(root.obs), "censor left the request set in the leaf"
                    checked += 1
            if checked:
                print(f"OK self-check private={n} tag={rec['id']}:{d.msg}", flush=True)
                return 0
    raise SystemExit("self-check found no battle where the hypothesis moves differ from the request")


def _truth_parts(fp):
    moves, ability, item, tera = fp
    # Empty strings stay constraints. None would mean the attribute is unknown.
    return list(moves), ability, item, tera


async def run_posterior(ST, S, R, NS, args) -> dict:
    from k1_audit import claim_record
    from porygon import inference
    recs = ST.records([args.records], "6771931", args.post_seed)
    rows = []
    errors = 0
    first_err = ""
    skipped_dup = 0
    skipped_lib = 0
    seen: set[str] = set()
    n = 0
    for rec in recs:
        if n >= args.post_decisions:
            break
        if not claim_record(seen, rec["id"]):
            skipped_dup += 1
            continue
        targets = ST.targets(rec, args.post_per, args.post_seed)
        async for d, battle, _first, _logged in ST.replay_targets(rec, R, NS, 9, targets):
            if n >= args.post_decisions:
                break
            # targets() already kept decisions with at least two logged legal actions.
            tag = f"{rec['id']}:{d.msg}"
            try:
                slots = public_slots(battle)
                ev = inference.evidence(battle._replay_data, battle.player_role or "p1")
                req = _request_tera(battle)
                keys = list(battle.team)
                mons = list(battle.team.values())
                pending = []
                for slot, ident, mon in zip(slots, keys, mons):
                    item_known = slot.key in ev.item
                    if not score_revealed(slot.public.moves, slot.public.ability, slot.public.tera, item_known):
                        continue
                    truth = _truth(mon, req.get(ident, ""))
                    t_moves, t_ab, t_item, t_tera = _truth_parts(truth)
                    _sp, _lv, ocands, ow = candidate_sets(
                        slot.species, slot.level, t_moves, t_ab, t_item if t_item != "" else "", t_tera,
                        None, slot.key, False,
                    )
                    if fingerprint_mass(ow, set_rows(ocands), truth) <= 0.0:
                        skipped_lib += 1
                        continue
                    q_item = ev.item.get(slot.key)
                    _sp, _lv, qc, qw = candidate_sets(
                        slot.species, slot.level, slot.public.moves, slot.public.ability, q_item,
                        slot.public.tera, ev, slot.key, ev.lead == slot.key,
                    )
                    _sp, _lv, sc, sw = candidate_sets(
                        slot.species, slot.level, [], None, None, None, None, slot.key, False,
                    )
                    pq, correct, conf = mode_call(qw, set_rows(qc), truth)
                    ps = fingerprint_mass(sw, set_rows(sc), truth)
                    pending.append({
                        "id": tag, "species": slot.species,
                        "nll_q": nll(pq), "nll_s": nll(ps),
                        "p_q": pq, "p_s": ps, "correct": bool(correct), "conf": conf,
                    })
                rows.extend(pending)
                n += 1
                if n % 50 == 0:
                    print(f"posterior {n} mons={len(rows)}", flush=True)
            except Exception as e:
                errors += 1
                if not first_err:
                    first_err = f"{type(e).__name__}: {e}"
                print(f"posterior error {errors}: {first_err}", flush=True)
                if errors >= 10 and errors / max(1, errors + n) > 0.5:
                    raise RuntimeError(first_err) from e
    nll_q = float(np.mean([r["nll_q"] for r in rows])) if rows else float("nan")
    nll_s = float(np.mean([r["nll_s"] for r in rows])) if rows else float("nan")
    ece_q = ece([(r["conf"], r["correct"]) for r in rows]) if rows else float("nan")
    decided = posterior_verdict(n, errors, len(rows), nll_q, nll_s, ece_q)
    decided.update({
        "first_error": first_err, "skipped_duplicate": skipped_dup, "skipped_library": skipped_lib,
        "rows": rows,
    })
    return decided


async def run_invariance(ST, S, R, NS, net, pool, LA, args) -> dict:
    from k1_audit import claim_record, mutable_bench
    from porygon import inference
    from porygon import v3leaf as L
    recs = ST.records([args.records], "6771931", args.seed)
    rows = []
    errors = 0
    first_err = ""
    skipped_dup = 0
    skipped_im = 0
    seen: set[str] = set()
    for rec in recs:
        if len(rows) >= args.decisions:
            break
        if not claim_record(seen, rec["id"]):
            skipped_dup += 1
            continue
        targets = ST.targets(rec, args.inv_per, args.seed)
        async for d, battle, first, _logged in ST.replay_targets(rec, R, NS, 9, targets):
            if len(rows) >= args.decisions:
                break
            _probs, mask, _win = NS.net_forward(net, battle)
            if int(mask.sum()) < 2:
                continue
            tag = f"{rec['id']}:{d.msg}"
            try:
                hist = S.History(battle)
                opp_rng = random.Random(f"{args.seed}:{tag}:opp")
                convs = [S.convert(battle, opp_rng, first, hist) for _ in range(args.worlds)]
                n_private = len(mutable_bench(convs[0]))
                if n_private == 0:
                    skipped_im += 1
                    continue
                slots = public_slots(battle)
                ev = inference.evidence(battle._replay_data, battle.player_role or "p1")
                root = L.LeafRoot(battle, first)
                legal = np.ones(mask.shape, dtype=bool)
                cache: dict = {}
                phys = [team_physical(c) for c in convs]
                base = await repaired_reply(
                    pool, LA, net, battle, convs, slots, ev, root, legal,
                    args.seed, tag, args.beliefs, cache, phys,
                )
                if base["n_matched"] < 2:
                    raise RuntimeError(f"only {base['n_matched']} base belief worlds matched")
                tvs = []
                diffs = 0
                matched = [base["n_matched"]]
                for k in range(args.perms):
                    prng = random.Random(f"{args.seed}:{tag}:perm:{k}")
                    picks, n_pick = _picks(convs, prng)
                    if n_pick != n_private:
                        raise RuntimeError(f"drew {n_pick} bench sets, mutable {n_private}")
                    alts = _permute(convs, picks)
                    alt = await repaired_reply(
                        pool, LA, net, battle, alts, slots, ev, root, legal,
                        args.seed, tag, args.beliefs, cache, phys,
                    )
                    tv = aligned_tv(base["by_index"], base["cols"], alt["by_index"], alt["cols"], pair_tv)
                    diff = _meta_diffs(base["metas"], alt["metas"])
                    if diff:
                        tv = 1.0
                    tvs.append(tv)
                    diffs += diff
                    matched.append(alt["n_matched"])
                rows.append({
                    "id": tag,
                    "max_tv": float(max(tvs) if tvs else 1.0),
                    "n_private": int(n_private),
                    "n_matched": int(min(matched)),
                    "n_state_diffs": int(diffs),
                })
                print(
                    f"scored {len(rows)} private={n_private} matched>={min(matched)} "
                    f"tv={rows[-1]['max_tv']:.3g} diffs={diffs}",
                    flush=True,
                )
            except Exception as e:
                errors += 1
                if not first_err:
                    first_err = f"{type(e).__name__}: {e}"
                print(f"error {errors}: {first_err}", flush=True)
                if errors >= 10 and errors / max(1, errors + len(rows)) > 0.5:
                    raise RuntimeError(first_err) from e
    decided = invariant_verdict(rows, errors)
    decided.update({
        "first_error": first_err, "skipped_duplicate": skipped_dup,
        "skipped_immutable": skipped_im, "rows": rows,
    })
    return decided


def _write(out: Path, body: dict, inv_rows: list, post_rows: list) -> None:
    out.mkdir(parents=True, exist_ok=True)
    metrics = {k: v for k, v in body.items() if k not in ("rows",)}
    # Nested verdicts still carry their rows. Drop those from metrics.
    for key in ("invariant", "posterior"):
        if key in metrics and isinstance(metrics[key], dict):
            metrics[key] = {k: v for k, v in metrics[key].items() if k != "rows"}
    tmp = out / "metrics.json.tmp"
    tmp.write_text(json.dumps(metrics, indent=1))
    os.replace(tmp, out / "metrics.json")
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in inv_rows))
    (out / "posterior_rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in post_rows))
    lines = [f"DECISION: {body['decision']}", *body.get("reasons", []),
             "This result does not authorise Stage 1."]
    v = out / "VERDICT.txt.tmp"
    v.write_text("\n".join(lines) + "\n")
    os.replace(v, out / "VERDICT.txt")


def _fail(out: Path, reason: str) -> int:
    _write(out, {"decision": "FAILED", "reasons": [reason], "invariant": {"reasons": [reason]},
                 "posterior": {"reasons": []}}, [], [])
    print(f"DECISION: FAILED\n{reason}", flush=True)
    return 0


async def amain() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--records", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--decisions", type=int, default=N_INV)
    ap.add_argument("--perms", type=int, default=N_PERMS)
    ap.add_argument("--worlds", type=int, default=WORLDS)
    ap.add_argument("--beliefs", type=int, default=N_BELIEFS)
    ap.add_argument("--inv-per", type=int, default=INV_PER)
    ap.add_argument("--post-decisions", type=int, default=N_POST)
    ap.add_argument("--post-per", type=int, default=POST_PER)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--post-seed", type=int, default=POST_SEED)
    ap.add_argument("--official", action="store_true")
    ap.add_argument("--self-check", action="store_true")
    args = ap.parse_args()
    if args.self_check:
        return await self_check(args)
    if args.official and (
        args.decisions != N_INV or args.perms != N_PERMS or args.worlds != WORLDS
        or args.beliefs != N_BELIEFS or args.inv_per != INV_PER
        or args.post_decisions != N_POST or args.post_per != POST_PER
        or args.seed != SEED or args.post_seed != POST_SEED
    ):
        return _fail(args.out, "official arguments differ from the pre-registration")
    if args.official and ((args.out / "VERDICT.txt").exists() and (args.out / "VERDICT.txt").stat().st_size > 0):
        print("result already present", flush=True)
        return 0
    import torch
    from porygon import lookahead2 as LA
    torch.set_num_threads(1)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    if args.official and (not torch.cuda.is_available() or re.search(r"\bA[34]0\b", gpu)):
        return _fail(args.out, f"refusing to run on {gpu or 'cpu'}")
    if not args.ckpt:
        return _fail(args.out, "ckpt required")
    scripts = os.environ["K1_FASTENV_SCRIPTS"]
    sys.path.insert(0, scripts)
    import netsearch_study as ST
    NS, S, R = ST.setup("gen9randombattle")
    t0 = time.time()
    try:
        post = await run_posterior(ST, S, R, NS, args)
    except Exception as e:
        return _fail(args.out, f"posterior crashed: {type(e).__name__}: {e}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = ST.load_net(args.ckpt, device)
    pool = LA.LookaheadPool(args.workers)
    try:
        inv = await run_invariance(ST, S, R, NS, net, pool, LA, args)
    except Exception as e:
        return _fail(args.out, f"invariance crashed: {type(e).__name__}: {e}")
    finally:
        await pool.close()
    wall = round(time.time() - t0, 1)
    if not args.official:
        args.out.mkdir(parents=True, exist_ok=True)
        smoke = {
            "post_n": post["n"], "post_errors": post["errors"], "post_mons": post["n_mons"],
            "post_nll_q": post["nll_q"], "post_nll_static": post["nll_static"],
            "inv_n": inv["n"], "inv_errors": inv["errors"],
            "max_tv": inv["rows"][0]["max_tv"] if inv["rows"] else None,
            "n_private": inv["rows"][0]["n_private"] if inv["rows"] else 0,
            "n_matched": inv["rows"][0]["n_matched"] if inv["rows"] else 0,
            "n_state_diffs": inv["rows"][0]["n_state_diffs"] if inv["rows"] else None,
            "first_error": inv["first_error"] or post["first_error"],
            "wall_s": wall, "device": device,
        }
        (args.out / "smoke.json").write_text(json.dumps(smoke, indent=1))
        print(f"smoke {smoke}", flush=True)
        ok = (
            smoke["post_errors"] == 0 and smoke["post_n"] >= 1 and smoke["post_mons"] >= 1
            and smoke["inv_errors"] == 0 and smoke["inv_n"] >= 1
            and smoke["n_private"] >= 1 and smoke["n_matched"] >= 2
            and smoke["max_tv"] is not None and smoke["max_tv"] <= 1e-6
            and smoke["n_state_diffs"] == 0
        )
        return 0 if ok else 1
    joint = joint_verdict(inv, post)
    body = {
        "decision": joint["decision"], "reasons": joint["reasons"],
        "invariant": inv, "posterior": post,
        "wall_s": wall, "device": device, "gpu": gpu,
    }
    _write(args.out, body, inv["rows"], post["rows"])
    print(f"DECISION: {joint['decision']}", flush=True)
    for line in joint["reasons"]:
        print(line, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(amain()))
