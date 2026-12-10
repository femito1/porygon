"""Exploratory item and neutral move-order diagnostics on the lead prior panel."""
import gzip
import json
import sys
from collections import Counter
from functools import cache

from porygon.inference import LEAD_SMOOTHING
from porygon.v2.encoder import gendata, library, set_species
from scripts.netv2_early_turn.audit import interval


def speed(species, level, ev, iv, item):
    base = gendata(9).pokedex[species]["baseStats"]["spe"]
    stat = (2 * base + iv + ev // 4) * level // 100 + 5
    return stat * 3 // 2 if item == "choicescarf" else stat


def race(ours, foe):
    return 0.5 if ours == foe else float(ours > foe)


@cache
def worlds(species, level):
    _, sets = library(9)[set_species(9, species)]
    return [(s.item, speed(species, level, s.evs["spe"], s.ivs["spe"], s.item),
             s.n, s.n_lead + LEAD_SMOOTHING * s.n) for s in sets]


def true_speed(lead):
    species, _, level, item, _, _, _, evs, ivs, *_ = lead
    return speed(species, level, int(evs.split(",")[-1]), int(ivs.split(",")[-1]), item)


def score(leads):
    flip_wins = flips = 0
    item_gain, order_gain = Counter(), []
    for pair in zip(leads[::2], leads[1::2], strict=True):
        brier = []
        for ours, foe in (pair, pair[::-1]):
            species, _, level, item, *_ = foe
            ours_speed = true_speed(ours)
            target = race(ours_speed, true_speed(foe))
            predictions, losses = [], []
            for column in (2, 3):
                candidates = worlds(species, level)
                total = sum(w[column] for w in candidates)
                predicted_items = Counter()
                for w in candidates:
                    predicted_items[w[0]] += w[column] / total
                losses.append({k: (p - (k == item))**2 for k, p in predicted_items.items()})
                predictions.append(sum(race(ours_speed, w[1]) * w[column] for w in candidates) / total)
            a, b = predictions
            brier.append((a - target)**2 - (b - target)**2)
            for k in losses[0]:
                item_gain[k] += (losses[0][k] - losses[1][k]) / len(leads)
            if (a > 0.5) != (b > 0.5):
                flips += 1
                flip_wins += target != 0.5 and (b > 0.5) == bool(target)
        order_gain.append(sum(brier) / 2)
    return {"directions": len(leads), "forecast_flips": flips, "lead_prior_correct_on_flip": flip_wins,
            "move_order_brier_reduction": interval(order_gain), "item_brier_reduction": dict(item_gain.most_common())}


if __name__ == "__main__":
    with gzip.open(sys.argv[1], "rt") as stream:
        leads = [json.loads(line)[0] for line in stream]
    print(json.dumps(score(leads), indent=2, allow_nan=False))
