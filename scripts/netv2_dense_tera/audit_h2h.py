"""Strict fixed-n check for spd_h2h records, reusing the benchmark pair audit."""
import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.research.audit_fixed_benchmark import audit


def seed_words(seed, pair, which):
    if type(seed) is not int or not 0 <= seed < 2**24 or type(pair) is not int or not 0 <= pair < 2**38:
        raise ValueError("seed/pair outside spd_host's injective mapping")
    mask = 2**64 - 1
    x = ((seed << 40) | (pair << 2) | which) + 0x9e3779b97f4a7c15
    x &= mask
    x = ((x ^ (x >> 30)) * 0xbf58476d1ce4e5b9) & mask
    x = ((x ^ (x >> 27)) * 0x94d049bb133111eb) & mask
    x ^= x >> 31
    return [(x >> shift) & 0xffff for shift in (0, 16, 32, 48)]


def audit_records(records, expected_pairs, expected_exp, first_pair=0, experiment_seed=1):
    rows, errors = [], []
    if not expected_exp:
        raise ValueError("expected experiment fingerprint is required")
    for record in records:
        pid, games = record.get("pair"), record.get("games")
        if type(pid) is int and 0 <= pid < 2**38:
            if record.get("seed") != seed_words(experiment_seed, pid, 0) or record.get("team_seed") != [seed_words(experiment_seed, pid, i) for i in (1, 2)]:
                errors.append(f"pair {pid}: seed/team seeds differ from the planned mapping")
        if record.get("exp") != expected_exp:
            errors.append(f"pair {pid}: experiment fingerprint mismatch")
        if not isinstance(games, list) or len(games) != 2:
            errors.append(f"pair {pid}: expected two games")
            continue
        score = 0.0
        for index, game in enumerate(games):
            if not isinstance(game, dict) or game.get("winner") not in ("A", "B", "tie"):
                errors.append(f"pair {pid}/{index}: invalid game/winner")
                continue
            if game.get("void") is not False or game.get("truncated") is not False:
                errors.append(f"pair {pid}/{index}: void/truncated/missing status")
            score += {"A": 1.0, "B": 0.0, "tie": 0.5}[game["winner"]] / 2
            offset_pid = pid - first_pair if type(pid) is int else pid
            rows.append(dict(roomid=f"pair-{pid}-game-{index}", pair=offset_pid, game=index,
                             p1="A", p2="B", winner="" if game["winner"] == "tie" else game["winner"]))
        stored = record.get("score")
        if type(stored) not in (float, int) or not math.isfinite(stored) or abs(stored - score) > 1e-12:
            errors.append(f"pair {pid}: score disagrees with outcomes")
    result = audit(rows, ["A"], expected_pairs)
    result["errors"].extend(errors)
    if result["errors"]:
        result["status"] = "INCOMPLETE_OR_INVALID"
    result["expected_exp"] = expected_exp
    result["expected_pair_range"] = [first_pair, first_pair + expected_pairs]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="+", type=Path)
    parser.add_argument("--expected-pairs", type=int, required=True)
    parser.add_argument("--exp", required=True)
    parser.add_argument("--first-pair", type=int, default=0)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    records, metadata_errors = [], []
    for path in args.records:
        part = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        meta = json.loads(path.with_suffix(".meta.json").read_text())
        if meta.get("status") != "done" or meta.get("exp") != args.exp or meta.get("seed") != args.seed or meta.get("format") != "gen9randombattle" or meta.get("pairs") != len(part) or meta.get("first") != min(r["pair"] for r in part) or meta.get("end") != max(r["pair"] for r in part) + 1:
            metadata_errors.append(f"{path}: inconsistent shard metadata")
        records.extend(part)
    result = audit_records(records, args.expected_pairs, args.exp, args.first_pair, args.seed)
    if metadata_errors:
        result["errors"].extend(metadata_errors)
        result["status"] = "INCOMPLETE_OR_INVALID"
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["status"] == "COMPLETE" else 2)


if __name__ == "__main__":
    main()
