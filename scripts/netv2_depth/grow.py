"""Add transformer blocks to a network without changing anything it does: the new blocks come last, their two outputs start at zero, so each passes its input on.
python -m scripts.netv2_depth.grow IN.pt OUT.pt LAYERS [SEED]"""
import sys

import torch
from porygon.v2.model import Net, net_from_checkpoint, save


def grow(net, layers, seed=0):
    old, heads = net.cfg["n_layers"], net.cfg["n_heads"]
    assert layers > old
    torch.manual_seed(seed)
    tables = {k: getattr(net, f"ent_{k}").table for k in ("species", "moves", "items", "abilities") if getattr(net, f"ent_{k}").table is not None} or None
    new = Net(net.gen, tables=tables, **{**net.cfg, "n_layers": layers})
    fresh, state = new.state_dict(), net.state_dict()
    for k, v in state.items():
        if k.startswith("pair_mlp.2."):  # the attention bias of the pairs, one slice per block: none for the new blocks
            fresh[k].zero_()
            fresh[k][:old * heads] = v
        elif k in fresh:
            assert fresh[k].shape == v.shape, k
            fresh[k] = v
    for i in range(old, layers):
        for k in fresh:
            if k.startswith(f"blocks.{i}.") and (".proj." in k or (".ffn." in k and k.split(".")[4] == "2")):
                fresh[k].zero_()
    new.load_state_dict(fresh)
    if getattr(net, "own_tera_visible", False):
        new.own_tera_visible = True
    return new


if __name__ == "__main__":
    ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
    save(grow(net_from_checkpoint(ck), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 0), sys.argv[2])
