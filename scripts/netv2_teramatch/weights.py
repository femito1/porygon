"""The attacks whose power goes by weight, against Showdown's rules, for every species of the random-battle sets and every pair of them (tests/test_v2_damage.py on the CPU, gpucheck.py on a graphics card)."""
import json
import math
from pathlib import Path

import numpy as np
import torch

from porygon.v2 import tables as T
from porygon.v2.damage import DamageFeatures
from porygon.v2.spec import INDEX


def weight_errors(device="cpu", wrap=lambda f: f):
    """(species, pairs) whose Low Kick / Heavy Slam power is not Showdown's, over all species of the random-battle sets. The reference is counted in whole hectograms (data/moves.ts: grassknot, heavyslam)."""
    names = json.loads((Path(T.__file__).parent.parent / "data/gen9randombattle_sets.json").read_text())
    kg = T.species_raw(9)["weight"][[INDEX["species"][n] for n in names if n in INDEX["species"]]]
    hg = np.round(kg.astype(np.float64) * 10).astype(np.int64)
    low = np.select([hg >= 2000, hg >= 1000, hg >= 500, hg >= 250, hg >= 100], [120, 100, 80, 60, 40], 20)
    slam = np.select([hg[:, None] >= k * hg[None] for k in (5, 4, 3, 2)], [120, 100, 80, 60], 40)
    layer = DamageFeatures(9).to(device)
    log_weight = torch.tensor([math.log10(max(x / 10, 0.1)) / 3 for x in hg.tolist()], dtype=torch.float32, device=device)  # as both encoders write it

    def power(x):
        w = torch.pow(10.0, 3 * x)  # as the layer reads it
        return layer._low_kick(w), layer._heavy_slam(w[:, None] / w[None].clamp(min=0.1))
    a, b = wrap(power)(log_weight)
    assert len(hg) >= 500 and (np.isin(hg, [100, 250, 500, 1000, 2000])).sum() >= 10
    return int((a.cpu().numpy() != low).sum()), int((b.cpu().numpy() != slam).sum())
