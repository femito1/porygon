"""Compare original and compact historical opponents on matched battle trajectories."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

from porygon.v2.model import load
from scripts.netv2_early_turn.early_ko import paired_interval
from scripts.netv2_early_turn.free_entry import SCORE
from scripts.netv2_early_turn.pilot import HOST, Host, chunks, play, rng, words
from scripts.profile_snapshot_storage import packed


def terminal_results(host, focal, opponent, pairs, seed, batch):
    outcomes = {}

    def unexpected_root(*_):
        raise ValueError("Benchmark host captured a root")

    def finish(state):
        outcome = state["winner"]
        assert state["terminal"] and not state["truncated"] and outcome in SCORE
        assert state["id"] not in outcomes
        outcomes[state["id"]] = {key: state[key] for key in ("id", "turn", "winner", "rejections")}

    for ids in chunks(list(range(2 * pairs)), batch):
        battle_specs, streams = [], {}
        for ident in ids:
            index, swap = divmod(ident, 2)
            teams = [words(seed, 0, index, role) for role in (1, 2)]
            if swap:
                teams.reverse()
            battle_specs.append({"id": ident, "seed": words(seed, 0, index, 0), "teamSeeds": teams})
            for side in (0, 1):
                streams[ident, side] = rng(seed, 1, index, swap, side)
        play(host, (focal, opponent), "cpu", host.call("new", batch=battle_specs), streams, unexpected_root, finish)
    assert set(outcomes) == set(range(2 * pairs))
    return [outcomes[index] for index in range(2 * pairs)]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def assess(args):
    focal = load(args.focal, "cpu")
    with subprocess.Popen([os.environ.get("PORYGON_NODE", "node"), str(HOST)],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as process:
        host = Host(process, False, capture_roots=False)
        try:
            with args.records.open("x") as stream:
                for i, path in enumerate(args.checkpoints):
                    target = args.records.parent / f"packed-{path.name}"
                    ref, converted = packed(path, target)
                    assert ref.gen == focal.gen == 9
                    assert not getattr(ref, "own_tera_visible", False)
                    compact = load(target, "cpu")
                    seed = args.seed + i
                    start = time.perf_counter()
                    a = terminal_results(host, focal, ref, args.pairs, seed, args.batch)
                    b = terminal_results(host, focal, compact, args.pairs, seed, args.batch)
                    identity = None
                    if args.identity_check:
                        identity = terminal_results(host, focal, ref, args.pairs, seed, args.batch)
                        assert identity == a
                    print(json.dumps({"original_sha256": digest(path), "packed_sha256": digest(target),
                                      "checkpoint": path.name, "seed": seed, "pairs": args.pairs,
                                      "reference": a, "packed": b, "identity_verified": identity is not None,
                                      "packed_size": target.stat().st_size, "converted": converted,
                                      "elapsed_s": time.perf_counter() - start}), file=stream, flush=True)
        finally:
            process.stdin.close()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if process.returncode:
            raise SystemExit(process.returncode)


def audit(rows):
    all_differences = []
    summary = []
    for r in rows:
        n = r["pairs"]
        a, b = r["reference"], r["packed"]
        assert len(a) == len(b) == 2 * n
        assert [g["id"] for g in a] == [g["id"] for g in b] == list(range(2 * n))
        changes = [SCORE[y["winner"]] - SCORE[x["winner"]] for x, y in zip(a, b, strict=True)]
        pairs = [(changes[i] + changes[i + 1]) / 2 for i in range(0, 2 * n, 2)]
        all_differences.extend(pairs)
        estimate = paired_interval(pairs)
        estimate.update(checkpoint=r["checkpoint"], pairs=n, differing_winners=sum(x != 0 for x in changes),
                        identical_terminal_metadata=sum(x == y for x, y in zip(a, b, strict=True)))
        summary.append(estimate)
    total = paired_interval(all_differences)
    changed_pairs = sum(d != 0 for d in all_differences)
    n = len(all_differences)
    # If all sampled pair contrasts are zero, bound the rate of nonzero contrasts.
    # Their magnitude is at most one, so this also gives an absolute effect bound.
    if changed_pairs == 0:
        bound = -math.expm1(math.log(0.05) / n)
        total["ci95"] = [-bound, bound]
    total.update(pairs=n, changed_pairs=changed_pairs)
    return {"pooled_score_delta": total, "per_checkpoint": summary,
            "under_one_point": total["ci95"][0] > -0.01 and total["ci95"][1] < 0.01}


if __name__ == "__main__":
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("records", type=Path)
    options.add_argument("--focal", type=Path)
    options.add_argument("--checkpoint", dest="checkpoints", type=Path, action="append")
    options.add_argument("--pairs", type=int, default=128)
    options.add_argument("--batch", type=int, default=48)
    options.add_argument("--seed", type=int, required=True)
    options.add_argument("--identity-check", action="store_true")
    options.add_argument("--audit", action="store_true")
    arguments = options.parse_args()
    if arguments.audit:
        with arguments.records.open() as stream:
            records = list(map(json.loads, stream))
        assert records and all(row["seed"] == arguments.seed + i and row["pairs"] == arguments.pairs
                               for i, row in enumerate(records))
        if not arguments.identity_check:
            assert len(records) == 3
        print(json.dumps(audit(records), indent=2))
    else:
        if arguments.focal is None or not arguments.checkpoints or min(arguments.pairs, arguments.batch) < 2:
            options.error("Collection requires checkpoints, a focal policy, and positive counts")
        assess(arguments)
