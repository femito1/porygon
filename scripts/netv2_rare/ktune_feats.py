"""KTUNE step 2a: what the policy head of S sees for moves a and b, once per stored position, with all per-pair results (ktune_learn.py trains on it).
usage: ktune_feats.py LABELS_GLOB UNIFORM_GLOB S.pt OUT.pt   (from the RARE code folder; loads and splits the rows with learn.py's own code)"""
import sys
from pathlib import Path
src = (Path(__file__).parent / "learn.py").read_text().split("res = {}")[0]
old = "halves[i] = d[::2].mean(), d[1::2].mean()"
assert src.count(old) == 1
PAIRS = {}
exec(src.replace(old, old + "; PAIRS.setdefault(f\"{seed}:{r['id']}\", d)"))  # the main set is read first; the uniform set has some of the same games
from porygon.v2.model import TERA_OFFSET
D = np.stack([PAIRS[g] for g in G]).astype(np.float32)
assert D.shape == (len(G), 8) and np.allclose(D.mean(1), Y, atol=1e-6)
net = load(snet, dev).eval(); grab = {}; net.policy_head.register_forward_pre_hook(lambda m, a: grab.update(x=a[0])); xs = []
slot = lambda a: torch.where(a < 10, a, a - TERA_OFFSET + 10)  # 6 mons, 4 moves, 4 tera moves
with torch.no_grad():
    for i in range(0, len(G), 1024):
        bt = batch_to_tensors(P.rows(np.arange(i, min(i + 1024, len(G)))), dev)
        with torch.autocast("cuda", dtype=torch.bfloat16): net({k: v for k, v in bt.items() if not k.startswith("rare_")}, aux=False)
        x = grab["x"].float(); r = torch.arange(len(x), device=dev); xs.append(torch.stack([x[r, slot(bt["rare_a"].long())], x[r, slot(bt["rare_b"].long())]], 1).half().cpu())
x = torch.cat(xs); assert torch.isfinite(x).all(); say("features", tuple(x.shape))
torch.save({"x": x, "D": torch.from_numpy(D), "tr": tr, "va": va, "te": te, "f": F, "games": G.tolist()}, out); say("DONE")
