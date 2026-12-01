"""K0 diagnostic runner. Rules: K0-PREREG.md. Does not modify lookahead2 or the K1 repair."""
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from k0_decide import (  # noqa: E402
    CLASSES, N_MIN, TARGET_TURN, argmax_action, average_q, classify, pick_turn, pool_call, report,
    wr_frozen_values,
)

N_DECISIONS = 200
WORLDS = 8
N_BELIEFS = 4
SEED = 8281301
POOL_LOG = "/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9q/handover-a30/train.log"


def as_truth(team: list[dict]) -> list[dict]:
    from porygon import inference
    out = []
    for t in team:
        raw = t.get("speciesId") or t.get("species") or ""
        out.append({
            "speciesId": inference.set_species(raw),
            "level": t.get("level", 100),
            "moves": list(t.get("moves") or []),
            "ability": t.get("ability") or "",
            "item": t.get("item") or "",
            "evs": t.get("evs") or {},
            "ivs": t.get("ivs") or {},
            "teraType": t.get("teraType") or t.get("tera_type") or "",
            "role": t.get("role") or "",
        })
    return out


async def true_values(pool, LA, leaf, battle, legal, first, rng, truth):
    from k1_audit import expand_keep, leaf_score, payoff_mats
    from porygon import search as S
    from porygon import v3leaf as L
    hist = S.History(battle)
    conv = S.convert(battle, rng, first, hist, truth=truth, oracle_all=True)
    root = L.LeafRoot(battle, first)
    got = await expand_keep(pool, LA, root, legal, [conv])
    world = got[0]
    if world is None:
        raise RuntimeError("oracle world failed")
    vals = await leaf_score(LA, leaf, [world])
    mat = payoff_mats([world], vals, LA)[0]
    if mat is None:
        raise RuntimeError("oracle matrix failed")
    rows, matrix, _cols = mat
    return {int(a): float(matrix[i].mean()) for i, a in enumerate(rows)}


async def leaf_action(pool, LA, leaf, battle, first, rng, mask) -> int:
    res = await LA.lookahead(
        pool, leaf, battle, first, rng, mask, worlds=WORLDS, min_prob=0.0, iters=1000,
    )
    return argmax_action(list(res.rows), list(res.q))


async def public_action(pool, LA, leaf, battle, convs, slots, ev, root, legal, seed, tag, phys) -> int:
    """Information-set action. Same worlds and hypotheses as the K1 repair, then our Q."""
    from k1_audit import payoff_mats
    from k1_public import draw_one_team
    from k1_repair import _cached_world, _solve, _stamp_trap, censored_root, materialize, public_trap_names
    rng = random.Random(f"{seed}:{tag}:belief")
    teams = [draw_one_team(slots, ev, rng) for _ in range(N_BELIEFS)]
    cache: dict = {}
    traps = public_trap_names(battle)
    packages = []
    for team in teams:
        built = []
        for i, conv in enumerate(convs):
            nxt, trapped = materialize(conv, slots, team, phys[i], traps)
            rooted = censored_root(root, nxt, slots, team, phys[i])
            _stamp_trap(rooted, trapped)
            built.append((rooted, nxt))
        loaded = await asyncio.gather(*(
            _cached_world(pool, LA, leaf, rooted, legal, nxt, cache) for rooted, nxt in built
        ))
        packages.append([pack for _key, pack in loaded])
    k = len(convs)
    usable = [i for i in range(k) if all(packages[z][i] is not None for z in range(N_BELIEFS))]
    kept_mats = [[] for _ in range(N_BELIEFS)]
    kept = []
    for i in usable:
        mats = []
        good = True
        for z in range(N_BELIEFS):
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
        for z in range(N_BELIEFS):
            kept_mats[z].append(mats[z])
    if len(kept) < 2:
        raise RuntimeError(f"only {len(kept)} repaired worlds matched")
    per = []
    for z in range(N_BELIEFS):
        common, sol = _solve(kept_mats[z], LA)
        per.append((common, sol.q))
    actions, q = average_q(per)
    return argmax_action(actions, q)


async def run(ST, S, R, NS, net, pool, LA, args) -> dict:
    from k1_audit import claim_record
    from k1_public import public_slots
    from k1_repair import team_physical
    from porygon import inference
    from porygon import v3leaf as L
    recs = ST.records([args.records], "6771931", args.seed)
    counts = {name: 0 for name in CLASSES}
    rows = []
    errors = 0
    first_err = ""
    seen: set[str] = set()
    skipped_dup = 0
    for rec in recs:
        if len(rows) >= args.decisions:
            break
        if not claim_record(seen, rec["id"]):
            skipped_dup += 1
            continue
        picked = pick_turn(rec["decisions"], TARGET_TURN)
        if picked is None:
            continue
        tag = f"{rec['id']}:{picked['idx']}"
        try:
            got = None
            async for d, battle, first, logged in ST.replay_targets(
                rec, R, NS, 9, {int(picked["idx"])},
            ):
                got = (d, battle, first, logged)
                break
            if got is None:
                raise RuntimeError("decision did not replay")
            _d, battle, first, logged = got
            probs, mask, _win = NS.net_forward(net, battle)
            if int((mask > 0).sum()) < 2:
                raise RuntimeError("fewer than 2 legal actions")
            legal = mask > 0
            a_pi = argmax_action(list(range(len(probs))), list(np.where(legal, probs, -np.inf)))
            a_play = int(logged["a"])
            leaf_rng = random.Random(f"{args.seed}:{tag}:leaf")
            a_leaf = await leaf_action(pool, LA, net, battle, first, leaf_rng, mask)
            hist = S.History(battle)
            opp_rng = random.Random(f"{args.seed}:{tag}:opp")
            convs = [S.convert(battle, opp_rng, first, hist) for _ in range(WORLDS)]
            slots = public_slots(battle)
            ev = inference.evidence(battle._replay_data, battle.player_role or "p1")
            root = L.LeafRoot(battle, first)
            phys = [team_physical(c) for c in convs]
            belief_legal = np.ones(mask.shape, dtype=bool)
            a_pub = await public_action(
                pool, LA, net, battle, convs, slots, ev, root, belief_legal, args.seed, tag, phys,
            )
            oracle_rng = random.Random(f"{args.seed}:{tag}:oracle")
            values = await true_values(
                pool, LA, net, battle, legal, first, oracle_rng, as_truth(rec["opp_team"]),
            )
            missing = [name for name, action in (
                ("play", a_play), ("pi", a_pi), ("leaf", a_leaf), ("pub", a_pub),
            ) if action not in values]
            if missing:
                raise RuntimeError(f"not in the oracle matrix: {', '.join(missing)}")
            label = classify(values[a_play], values[a_pi], values[a_leaf], values[a_pub])
            counts[label] += 1
            rows.append({
                "id": tag, "class": label,
                "a_play": a_play, "a_pi": a_pi, "a_leaf": a_leaf, "a_pub": a_pub,
                "v_play": values[a_play], "v_pi": values[a_pi],
                "v_leaf": values[a_leaf], "v_pub": values[a_pub],
            })
            print(f"classified {len(rows)} {label}", flush=True)
        except Exception as e:
            errors += 1
            if not first_err:
                first_err = f"{type(e).__name__}: {e}"
            print(f"error {errors}: {first_err}", flush=True)
            if errors >= 10 and errors / max(1, errors + len(rows)) > 0.5:
                raise RuntimeError(first_err) from e
    return {
        "n": len(rows), "errors": errors, "counts": counts, "rows": rows,
        "first_error": first_err, "skipped_duplicate": skipped_dup,
    }


def _write(out: Path, body: dict, rows: list) -> None:
    out.mkdir(parents=True, exist_ok=True)
    metrics = {k: v for k, v in body.items() if k != "rows"}
    tmp = out / "metrics.json.tmp"
    tmp.write_text(json.dumps(metrics, indent=1))
    os.replace(tmp, out / "metrics.json")
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    lines = [f"DECISION: {body['decision']}", *body.get("reasons", []),
             "This result does not authorise Stage 1."]
    v = out / "VERDICT.txt.tmp"
    v.write_text("\n".join(lines) + "\n")
    os.replace(v, out / "VERDICT.txt")


def _fail(out: Path, reason: str) -> int:
    _write(out, {"decision": "FAILED", "reasons": [reason]}, [])
    print(f"DECISION: FAILED\n{reason}", flush=True)
    return 0


async def amain() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--records", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--log", default=POOL_LOG)
    ap.add_argument("--decisions", type=int, default=N_DECISIONS)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--official", action="store_true")
    ap.add_argument("--self-check", action="store_true")
    args = ap.parse_args()
    if args.self_check:
        args.decisions = 1
        args.workers = 2
    if args.official and (
        args.decisions != N_DECISIONS or args.seed != SEED or args.log != POOL_LOG
    ):
        return _fail(args.out, "official arguments differ from the pre-registration")
    if args.official and (args.out / "VERDICT.txt").is_file() and (args.out / "VERDICT.txt").stat().st_size > 0:
        print("result already present", flush=True)
        return 0
    import torch
    from porygon import lookahead2 as LA
    torch.set_num_threads(1)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    if args.official and (not torch.cuda.is_available() or re.search(r"\bA[34]0\b", gpu)):
        return _fail(args.out, f"refusing to run on {gpu or 'cpu'}")
    if not args.ckpt:
        return _fail(args.out, "ckpt required") if args.official else 1
    scripts = os.environ["K1_FASTENV_SCRIPTS"]
    sys.path.insert(0, scripts)
    sys.path.insert(0, str(HERE.parent / "netv2_k1"))
    import netsearch_study as ST
    NS, S, R = ST.setup("gen9randombattle")
    text = Path(args.log).read_text(errors="replace")
    pool_line = pool_call(wr_frozen_values(text))
    if args.official and pool_line is None:
        return _fail(args.out, "pool line missing")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = ST.load_net(args.ckpt, device)
    pool = LA.LookaheadPool(args.workers)
    t0 = time.time()
    try:
        got = await run(ST, S, R, NS, net, pool, LA, args)
    except Exception as e:
        if args.official:
            return _fail(args.out, f"crashed: {type(e).__name__}: {e}")
        print(f"FAIL {type(e).__name__}: {e}", flush=True)
        return 1
    finally:
        await pool.close()
    if args.self_check:
        if got["n"] < 1 or got["errors"]:
            print(f"SELF-CHECK FAILED n={got['n']} errors={got['errors']} {got['first_error']}", flush=True)
            return 1
        row = got["rows"][0]
        print(f"OK self-check class={row['class']} tag={row['id']}", flush=True)
        return 0
    wall = round(time.time() - t0, 1)
    if not args.official:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "smoke.json").write_text(json.dumps({
            "n": got["n"], "errors": got["errors"], "class": (got["rows"] or [{}])[0].get("class", ""),
            "wall_s": wall, "device": device,
        }, indent=1))
        print(f"smoke n={got['n']} errors={got['errors']}", flush=True)
        return 0 if got["n"] >= 1 and got["errors"] == 0 else 1
    body = report(got["n"], got["errors"], got["counts"], pool_line)
    body.update({
        "first_error": got["first_error"], "skipped_duplicate": got["skipped_duplicate"],
        "wall_s": wall, "device": device, "gpu": gpu, "rows": got["rows"],
    })
    _write(args.out, body, got["rows"])
    print(f"DECISION: {body['decision']}", flush=True)
    for line in body["reasons"]:
        print(line, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(amain()))
