"""Compare the v2 set prior and the search's lead prior on fresh gen9 teams."""
import argparse
import gzip
import json
import math
from collections import Counter
from pathlib import Path

from porygon.inference import LEAD_SMOOTHING
from porygon.v2.encoder import library, set_species
from scripts.netv2_early_turn.audit import interval


def losses(sets, weights, truth):
    total = sum(weights)
    matching_mass = 0
    items = Counter()
    for row, weight in zip(sets, weights, strict=True):
        items[row.item] += weight / total
        if (tuple(sorted(row.moves)), row.ability, row.item, row.tera) == truth:
            matching_mass += weight
    if not matching_mass:
        return None
    item_loss = sum((prob - (item == truth[2]))**2 for item, prob in items.items())
    return -math.log(matching_mass / total), item_loss


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("teams", type=Path)
    p.add_argument("--count", type=int, default=4096)
    args = p.parse_args()
    with gzip.open(args.teams, "rt") as stream:
        teams = [json.loads(line) for line in stream]
    if len(teams) != args.count or any(len(team) != 6 for team in teams):
        raise ValueError("unexpected team count or size")
    log, brier = [], []
    for team in teams:
        species, _, _, item, ability, tera, moves, *_ = team[0]
        sp = set_species(9, species)
        if sp not in library(9):
            continue
        _, sets = library(9)[sp]
        truth = (tuple(sorted(moves.split(","))), ability, item, tera)
        baseline = losses(sets, [r.n for r in sets], truth)
        if baseline is None:
            continue
        conditioned = losses(sets, [r.n_lead + LEAD_SMOOTHING * r.n for r in sets], truth)
        log.append(baseline[0] - conditioned[0])
        brier.append(baseline[1] - conditioned[1])
    log_result, brier_result = interval(log), interval(brier)
    decision = ("ADVANCE" if len(log) == len(teams) and log_result[1][0] > 0
                and brier_result[0] >= .01 and brier_result[1][0] > 0 else "HOLD")
    print(json.dumps({"teams": len(teams), "supported_leads": len(log),
                      "joint_log_loss_reduction": log_result, "item_brier_reduction": brier_result,
                      "decision": decision}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
