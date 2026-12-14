"""Measure weight-only FP16 storage on frozen historical opponents."""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from porygon.v2.model import batch_to_tensors, load, model_keys


T = 0.5


@torch.inference_mode()
def policy(net, data, device):
    parts = []
    for start in range(0, len(data["action_mask"]), 64):
        tensors = batch_to_tensors({k: v[start:start + 64] for k, v in data.items()}, device)
        output = net(tensors, aux=False)["logits"]
        parts.append(torch.log_softmax(output.float() / T, dim=-1).cpu())
    return torch.cat(parts)


def packed(path, target):
    net = load(path, "cpu")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint["state_dict"]
    names = {name for name, value in net.named_parameters() if value.dtype == torch.float32}
    converted = {key: (value.half() if key in names else value) for key, value in state.items()}
    for key in names:
        assert torch.isfinite(converted[key]).all(), key
    for key in set(state) - names:
        assert converted[key] is state[key]
    torch.save({**checkpoint, "state_dict": converted}, target)
    return net, len(names)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("fixture", type=Path)
    cli.add_argument("checkpoints", nargs="+", type=Path)
    cli.add_argument("--device", default="cpu")
    opts = cli.parse_args()
    keys = model_keys(9)
    fixture = np.load(opts.fixture)
    data = {key: fixture["obs/" + key][:512] for key in keys}
    valid = torch.from_numpy(data["action_mask"] > 0)
    assert valid.shape[0] == 512
    records = []
    with tempfile.TemporaryDirectory(prefix="porygon-half-snapshots.") as scratch:
        for path in opts.checkpoints:
            target = Path(scratch) / path.name
            raw, parameters = packed(path, target)
            compact = load(target, opts.device)
            assert raw.gen == compact.gen == 9 and raw.cfg == compact.cfg
            for name, original in raw.named_buffers():
                assert torch.equal(compact.get_buffer(name).cpu(), original)
            a = policy(raw.to(opts.device), data, opts.device)
            b = policy(compact, data, opts.device)
            divergence = (a.exp() * torch.where(valid, a - b, 0)).sum(-1)
            tv = (a.exp() - b.exp()).abs().sum(-1) / 2
            records.append({"checkpoint": path.name, "original_bytes": path.stat().st_size,
                            "fp16_bytes": target.stat().st_size, "converted_parameters": parameters,
                            "mean_kl": float(divergence.mean().item()), "max_kl": float(divergence.max().item()),
                            "mean_total_variation": float(tv.mean().item()),
                            "greedy_disagreements": int((a.argmax(-1) != b.argmax(-1)).sum().item())})
            target.unlink()
    print(json.dumps({"device": opts.device, "temperature": T, "observations": len(valid), "checkpoints": records},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
