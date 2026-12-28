"""A trainer checkpoint with the two-sided Tera inputs added (cfg `tera_matchups`): the same network to the last bit (the new projection ends in zeros), the same counters, moving average and AdamW state, which is moved
by parameter NAME, because the positions in the optimizer's groups shift. Only the new parameters start without optimizer state; the moving average gets the same new projection.

    python -m scripts.netv2_teramatch.upgrade IN.pt OUT.pt [--seed 9123100]"""
import argparse
import copy
import os

import torch

from porygon.v2.model import ENTITY_KINDS, Net, net_from_checkpoint

NEW = "matchup_mlp."


def group_names(net):
    """Parameter names in the order of the optimizer's groups."""
    name = {id(p): n for n, p in net.named_parameters()}
    return [[name[id(p)] for p in g["params"]] for g in net.param_groups(0.01)]


def upgrade(ck, seed):
    assert ck.get("own_tera_visible") and not ck["cfg"].get("tera_matchups"), "needs a network that sees its own Tera types and has no such inputs yet"
    old, sd = net_from_checkpoint(ck), ck["state_dict"]
    torch.manual_seed(seed)
    net = Net(ck["gen"], tables={k: sd[f"ent_{k}.table"] for k in ENTITY_KINDS if f"ent_{k}.table" in sd} or None, **{**ck["cfg"], "tera_matchups": True})
    missing, extra = net.load_state_dict(sd, strict=False)
    new = [n for n, _ in net.named_parameters() if n.startswith(NEW)]
    assert sorted(missing) == sorted(new) and not [k for k in extra if not k.startswith("damage.")], (missing, extra)
    out = {**ck, "cfg": dict(net.cfg), "state_dict": net.state_dict()}
    if "optimizer" in ck:
        opt, before, after = ck["optimizer"], group_names(old), group_names(net)
        assert [len(g["params"]) for g in opt["param_groups"]] == [len(g) for g in before]
        state = {n: opt["state"][i] for g, names in zip(opt["param_groups"], before) for i, n in zip(g["params"], names) if i in opt["state"]}
        shape = {n: p.shape for n, p in net.named_parameters()}
        assert all(s["exp_avg"].shape == shape[n] == s["exp_avg_sq"].shape for n, s in state.items())
        groups, moved, k = [], {}, 0
        for g, names in zip(opt["param_groups"], after):
            groups.append({**copy.deepcopy({x: v for x, v in g.items() if x != "params"}), "params": list(range(k, k + len(names)))})
            moved |= {k + j: state[n] for j, n in enumerate(names) if n in state}
            k += len(names)
        assert len(moved) == len(state)
        out["optimizer"] = {"state": moved, "param_groups": groups}
    if "ema" in ck:
        out["ema"] = {**ck["ema"], "state_dict": {**ck["ema"]["state_dict"], **{n: net.state_dict()[n].clone() for n in new}}}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--seed", type=int, default=9123100)
    a = p.parse_args()
    out = upgrade(torch.load(a.src, map_location="cpu", weights_only=False), a.seed)
    torch.save(out, a.dst + ".tmp")
    os.replace(a.dst + ".tmp", a.dst)
    n = sum(v.numel() for k, v in out["state_dict"].items() if k.startswith(NEW))
    print(f"{a.dst}: {n:,} new parameters, {len(out.get('optimizer', {}).get('state', {}))} parameters keep their optimizer state, {out['counters']['steps']:,} steps")


if __name__ == "__main__":
    main()
