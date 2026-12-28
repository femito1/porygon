"""The gate on a graphics card before any training (docs/council/astra-20261227/TERA-MATCHUPS-REVIEW.md, 6): full precision (no TF32), the damage layers really compiled for CUDA, networks with and without the new
inputs side by side, a new projection that is not zero; every way to compute the logits within 1e-5 of the plain one, the upgraded network equal to the old one, and the compiled layers still in use afterwards.
Then the time and the memory of one forward and one training step for both kinds of network.

    python -m scripts.netv2_teramatch.gpucheck CHECKPOINT.pt [--rows 4000] [--micro 2048]"""
import argparse
import copy
import time

import torch

from porygon.v2.model import batch_to_tensors, model_keys, net_from_checkpoint
from porygon.v2.stacked import OppStack
from porygon.v2.train import Trainer
from scripts.netv2_teramatch.audit import positions
from scripts.netv2_teramatch.upgrade import upgrade


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--rows", type=int, default=4000)
    p.add_argument("--micro", type=int, default=2048)
    a = p.parse_args()
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    old, new = net_from_checkpoint(ck, dev).eval(), net_from_checkpoint(upgrade(ck, 9123100), dev).eval()
    ob = positions(old, a.rows, 9123191, dev)
    loud = copy.deepcopy(new)
    torch.manual_seed(1)
    with torch.no_grad():
        for q in loud.matchup_mlp[-1].parameters():
            q.normal_(std=0.2)
    loud2 = copy.deepcopy(loud)
    with torch.no_grad():
        loud2.policy_head[-1].weight.mul_(1.1)
    fast = {}
    for name, net in (("old", old), ("new", loud)):
        fast[name] = copy.deepcopy(net)
        t0 = time.time()
        fast[name].compile_damage()
        assert fast[name]._damage_compiled is not None
        fast[name].damage_features(batch_to_tensors({k: v[:100] for k, v in ob.items()}, dev))
        print(f"{name}: damage layer compiled for {torch.cuda.get_device_name()} in {time.time() - t0:.0f} s")
    # the trainer's rule for pool networks: each kind gets the layer of its own kind
    tr = object.__new__(Trainer)
    tr.actor = fast["new"]
    pool = [copy.deepcopy(loud2), copy.deepcopy(old), copy.deepcopy(old)]
    for n in pool:
        n.__dict__.pop("_damage_compiled", None)
        tr._share_damage(n)
    assert pool[0]._damage_compiled is fast["new"]._damage_compiled and pool[1]._damage_compiled is pool[2]._damage_compiled is not fast["new"]._damage_compiled
    worst, same = {}, True
    with torch.no_grad():
        for b in range(0, a.rows, 1000):
            part = {k: v[b:b + 1000] for k, v in ob.items()}
            t = batch_to_tensors(part, dev)
            legal = t["action_mask"] > 0
            x, y = old(t), new(t)
            same &= torch.equal(x["logits"], y["logits"]) and torch.equal(x["value"], y["value"])
            ref, ref2 = loud(t, aux=False)["logits"], loud2(t, aux=False)["logits"]
            got = {"compiled, new": (fast["new"](t, aux=False)["logits"], ref), "compiled, old": (fast["old"](t, aux=False)["logits"], x["logits"]),
                   "computed first": (fast["new"](t, dmg=fast["new"].damage_features(t), aux=False)["logits"], ref), "pool, new": (pool[0](t, aux=False)["logits"], ref2), "pool, old": (pool[1](t, aux=False)["logits"], x["logits"])}
            two = {k: v[:400] for k, v in part.items()}
            (s1, s2), _ = OppStack(fast["new"]).logits([fast["new"], pool[0]], [part, two])
            (s3, s4), _ = OppStack(pool[1]).logits([pool[1], pool[2]], [two, part])
            got |= {"stacked, new": (s1.to(dev), ref), "stacked, new, second": (s2.to(dev), ref2[:400]), "stacked, old": (s3.to(dev), x["logits"][:400]), "stacked, old, second": (s4.to(dev), x["logits"])}
            for k, (v, r) in got.items():
                d = (v - r)[legal[:len(r)]].abs()
                assert torch.isfinite(d).all(), (k, "numbers that are not finite")
                worst[k] = max(worst.get(k, 0.0), float(d.max()))
    print("largest difference of legal logits to the plain way: " + ", ".join(f"{k} {v:.1e}" for k, v in worst.items()))
    assert same, "the upgraded network gives other numbers than the old one"
    assert all(n._damage_compiled is not None for n in [*fast.values(), *pool]), "a compiled layer was given up"
    assert max(worst.values()) <= 1e-5, "more than 1e-5"
    # cost: features of a rollout, and one micro-batch forward and backward
    big = {k: torch.cat([torch.from_numpy(v)] * (1 + a.micro // a.rows))[:a.micro].numpy() for k, v in ob.items()}
    t = batch_to_tensors(big, dev, keys=model_keys(9))
    for name in ("old", "new"):
        net = copy.deepcopy(fast[name]).train()
        object.__setattr__(net, "_damage_compiled", fast[name]._damage_compiled)
        torch.cuda.reset_peak_memory_stats()
        times = []
        for part in ("features", "act", "step"):
            for i in range(13):
                if i == 3:
                    torch.cuda.synchronize()
                    t0 = time.time()
                if part == "features":
                    dmg = net.damage_features(t)
                elif part == "act":
                    with torch.no_grad():
                        net(t, aux=False)
                else:
                    out = net(t, dmg=dmg)
                    (out["logits"].clamp(min=-50).square().mean() + out["value"].square().mean()).backward()
                    net.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            times.append((time.time() - t0) * 100)
        print(f"{name}: {a.micro} positions: damage features {times[0]:.1f} ms, acting {times[1]:.1f} ms, training step {times[2]:.1f} ms, peak memory {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
    print("ACCEPTED on " + torch.cuda.get_device_name())


if __name__ == "__main__":
    main()
