"""newest.py FOLDER TRAINER_ARGS... : prints FOLDER's checkpoint with the most steps if it has more than the one that the trainer was told to go on from (its last --resume); else nothing."""
import sys
from pathlib import Path

import torch


def steps(path):
    try:
        return torch.load(path, map_location="cpu", mmap=True, weights_only=False)["counters"]["steps"]
    except Exception:  # missing, half written or something else: does not count
        return -1


if __name__ == "__main__":
    args = sys.argv[2:]
    told = [b for a, b in zip(args, args[1:]) if a == "--resume"]
    n, best = max(((steps(p), str(p)) for p in Path(sys.argv[1]).glob("ckpt_*.pt")), default=(-1, ""))
    if n > (steps(told[-1]) if told else -1):
        print(best)
