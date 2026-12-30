"""What the trainer's logs and checkpoints of noaux say, beside those of TERAMATCH's finished control (PREREG.md); no game result. Reading and checking are scripts/netv2_teramatch/budget.py's own.
budget.py DIR newest ARM STAGE, DIR check ARM STAGE : as there.
budget.py DIR end : EQUAL TIME, or NOT EQUAL TIME if the whole training times differ by more than 5%; both must have had the same decisions, and the side tasks must never have moved a weight of noaux."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.netv2_teramatch import budget as b  # noqa: E402

ARMS = ("control", "noaux")


def names(ck):
    """the optimizer's numbers of the parameters with their names"""
    from porygon.v2.model import net_from_checkpoint
    net = net_from_checkpoint(ck, "cpu")
    name = {id(p): n for n, p in net.named_parameters()}
    return dict(enumerate(name[id(p)] for g in net.param_groups(0.01) for p in g["params"]))


def side_moments(path):
    """the largest running mean of a gradient (Adam's first moment) among the side heads' own parameters: they get no gradient but the side tasks'. After n steps without one it is 0.9^n of what it was, so 0 at the end of a stage"""
    ck = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    n, state = names(ck), ck["optimizer"]["state"]
    side = [state[i]["exp_avg"] for i, x in n.items() if x.startswith("aux_")]
    assert len(side) == 22 and len(n) == len(state), (path, len(side), len(n), len(state))
    return max(float(x.abs().max()) for x in side)


def end(moments=side_moments):
    c, x = (b.spent(a, *b.BEFORE) for a in ARMS)
    sc, sx = (b.counters(b.D / a / "cd/final.pt")[0] - b.S0 for a in ARMS)
    fail = [sum(b.read(a, s)[1] for s in b.BEFORE) for a in ARMS]
    assert max(fail) <= 100, ("opponents that could not be loaded", fail)
    assert b.FEW or abs(sc - sx) <= 200000, ("not the same number of decisions", sc, sx)
    was, now = [moments(b.D / "control" / s / "final.pt") for s in b.BEFORE], [moments(b.D / "noaux" / s / "final.pt") for s in b.BEFORE]
    assert min(was) > 1e-9 and max(now) < 1e-6 * min(was), ("the side tasks had a gradient in noaux, or none in control", was, now)
    off = max(c, x) / min(c, x) - 1
    print(f"{'EQUAL TIME' if off <= .05 else 'NOT EQUAL TIME (more than 5%)'}: control {c:.2f} h, noaux {x:.2f} h ({100 * (x / c - 1):+.1f}%); control {sc / 1e6:.1f}M steps, noaux {sx / 1e6:.1f}M; opponents not loaded: {fail[0]} and {fail[1]}; "
          f"side heads' mean gradient at the ends of the stages: control {', '.join(f'{v:.0e}' for v in was)}, noaux {', '.join(f'{v:.0e}' for v in now)}")


if __name__ == "__main__":
    end() if sys.argv[2] == "end" else b.main()
