"""Audit fixed-size raw-versus-early search blocks and compare their paired scores."""
import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
from audit_fixed_benchmark import audit, norm  # noqa: E402


def records(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def read_block(path, pairs, *, against_foul_play=True):
    battles = records(path / "battles.jsonl")
    results = records(path / "results.jsonl")
    clients = {}
    refused = 0
    for r in results:
        if against_foul_play and r["status"] == "no_accept" and not r["battle"]:
            refused += 1
            continue
        if r["status"] not in {"win", "loss", "tie"} or not r["battle"] or r["battle"] in clients:
            raise ValueError(f"{path}: invalid or duplicate client record")
        clients[r["battle"]] = r

    player_key = "player" if against_foul_play else "a"
    opponent_key = "opponent" if against_foul_play else "b"
    report = audit(battles, {r[player_key] for r in clients.values()}, pairs)
    if report["status"] != "COMPLETE" or set(clients) != {r["roomid"] for r in battles}:
        raise ValueError(f"{path}: incomplete or unmatched terminal records")

    grouped = {}
    for row in battles:
        client = clients[row["roomid"]]
        player, opponent = norm(client[player_key]), norm(client[opponent_key])
        sides = [norm(row["p1"]), norm(row["p2"])]
        if player == opponent or set(sides) != {player, opponent}:
            raise ValueError(f"{path}: client disagrees with server participants")
        winner = norm(row["winner"] or "")
        expected = "tie" if not winner else "win" if winner == player else "loss"
        if client["status"] != expected:
            raise ValueError(f"{path}: client disagrees with server outcome")
        teams = (row["p1team"], row["p2team"])
        if any(not isinstance(team, list) or len(team) != 6 for team in teams):
            raise ValueError(f"{path}: missing full ordered teams")
        if sides[1] == player:
            teams = teams[::-1]
        score = {"win": 1, "loss": 0, "tie": 0.5}[expected]
        grouped.setdefault(row["pair"], {})[row["game"]] = teams, score

    ordered = {}
    for idx, pair in grouped.items():
        teams, first = pair[0]
        swapped, second = pair[1]
        if teams != swapped[::-1]:
            raise ValueError(f"{path}: team swap failed for pair {idx}")
        ordered[idx] = teams, (first + second) / 2

    if against_foul_play:
        iters = (path / "ITERS_OK").read_text()
        if not re.search(r"all iteration counts OK .*decisions [1-9]\d*", iters):
            raise ValueError(f"{path}: no completed fixed-budget searches")
    return ordered, refused


def compare(run, pairs_per_block, blocks, through_turn, smoke=False):
    if (run / "HARNESS_FAIL").exists() or (run / "ITERS_MISMATCH").exists():
        raise ValueError("harness failed")
    for arm in (1, 2):
        expected = {f"block-{i}" for i in range(1, blocks + 1)}
        actual = {p.name for p in (run / f"arm-{arm}").glob("block-*")}
        if actual != expected:
            raise ValueError(f"arm {arm}: block IDs differ from the plan")
    raw, early = [], []
    refusals = searches = overrides = 0
    for block in range(1, blocks + 1):
        paths = [run / f"arm-{arm}" / f"block-{block}" for arm in (1, 2)]
        (a, refused_a), (b, refused_b) = [read_block(p, pairs_per_block) for p in paths]
        refusals += refused_a + refused_b
        for i in range(pairs_per_block):
            if a[i][0] != b[i][0]:
                raise ValueError(f"block {block}, pair {i}: arms drew different full teams")
            raw.append(a[i][1])
            early.append(b[i][1])

        raw_gate = paths[0] / "gate.jsonl"
        if raw_gate.exists() and raw_gate.stat().st_size:
            raise ValueError(f"block {block}: raw arm searched")
        gate = records(paths[1] / "gate.jsonl")
        if not gate or any(type(r["turn"]) is not int or not 0 <= r["turn"] <= through_turn for r in gate):
            raise ValueError(f"block {block}: early arm did not search within the declared window")
        searches += len(gate)
        overrides += sum(r["override"] for r in gate)

    result = {"status": "SMOKE-PASS" if smoke else "COMPLETE", "pairs_per_arm": len(raw),
              "games_per_arm": 2 * len(raw), "pregame_refusals": refusals,
              "early_searches": searches, "early_overrides": overrides}
    if not smoke:
        differences = [b - a for a, b in zip(raw, early, strict=True)]
        mean = statistics.mean(differences)
        half = 1.96 * statistics.stdev(differences) / math.sqrt(len(differences))
        result.update(raw_score=statistics.mean(raw), early_score=statistics.mean(early),
                      early_minus_raw=mean, ci95=[mean - half, mean + half])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--pairs-per-block", type=int, required=True)
    parser.add_argument("--blocks", type=int, required=True)
    parser.add_argument("--through-turn", type=int, default=15)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.blocks < 1 or args.pairs_per_block < 2 or args.through_turn < 1:
        parser.error("use positive block/turn counts and at least two pairs per block")
    print(json.dumps(compare(args.run, args.pairs_per_block, args.blocks, args.through_turn,
                             smoke=args.smoke), indent=2))


if __name__ == "__main__":
    main()
