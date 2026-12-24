"""same.py A.pt B.pt : do two networks play the same? Largest difference of the move probabilities and of the win probability on 2,000 made-up positions; fails above 1 in 1,000."""
import sys

import numpy as np
import torch
from porygon.v2.model import load
from porygon.v2.synthetic import synthetic_obs

a, b = (load(f, "cpu").eval() for f in sys.argv[1:3])
worst = [0.0, 0.0]
for s in range(8):
    x = {k: torch.from_numpy(np.asarray(v)) for k, v in synthetic_obs(9, 250, 8, np.random.default_rng(s)).items()}
    x = {k: v if v.is_floating_point() else v.long() for k, v in x.items()}
    with torch.no_grad():
        p, q = a(x, aux=False), b(x, aux=False)
    worst = [max(worst[0], float((p["logits"].softmax(-1) - q["logits"].softmax(-1)).abs().max())), max(worst[1], float((p["value"] - q["value"]).abs().max()) / 2)]
print(f"largest difference: move {worst[0]:.1e}, win probability {worst[1]:.1e}")
sys.exit(max(worst) > 1e-3)
