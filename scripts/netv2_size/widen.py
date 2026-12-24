"""Make a network k times as wide without changing anything it plays: every channel of the body and every attention head is copied k times (the copies carry the same number), and whatever reads the
copies shares its old weight among them, unevenly at random (shares + noise that adds up to zero over the copies), so that training can pull the copies apart. Input embeddings, move vectors and the
hidden layer of the value head keep their size.
python -m scripts.netv2_size.widen IN.pt OUT.pt [--times 2] [--noise 1.0] [--seed 0] [--check]"""
import argparse
import re

import torch
from porygon.v2.model import Net, net_from_checkpoint, save

WRITE = ("mon_mlp", "field_mlp", "move_token", "tera_token")  # two layers, the hidden one as wide as the body: they write body vectors
HEADS = ("policy_head", "aux_moves", "aux_opp_switch", "aux_opp_move")  # the same, but they read body vectors; the two in MOVES read a move vector first
MOVES = ("aux_moves", "aux_opp_move")


def copies(w, k, dim=0):
    return torch.cat([w] * k, dim)


def share(w, k, d, fixed, noise, g):
    """Weights [out, fixed + n d] of a reader of n body vectors -> [out, fixed + n k d]; each body vector is k copies side by side."""
    out = [w[:, :fixed]]
    for s in range(fixed, w.shape[1], d):
        part = w[:, s:s + d]
        e = torch.randn(k, *part.shape, generator=g, dtype=torch.float64) * part.double().pow(2).mean().sqrt() * noise / k
        e -= e.mean(0)
        out += list((part.double() / k + e).to(w.dtype))
    return torch.cat(out, 1)


def widen(net, times=2, noise=1.0, seed=0):
    c, k, g = net.cfg, times, torch.Generator().manual_seed(seed)
    d, heads, layers, size = c["d_model"], c["n_heads"], c["n_layers"], c["d_model"] // c["n_heads"]
    tables = {x: getattr(net, f"ent_{x}").table for x in ("species", "moves", "items", "abilities") if getattr(net, f"ent_{x}").table is not None} or None
    new = Net(net.gen, tables=tables, **{**c, "d_model": k * d, "n_heads": k * heads})
    want, out = new.state_dict(), {}
    read = lambda w, fixed=0: share(w, k, d, fixed, noise, g)  # noqa: E731
    for name, w in net.state_dict().items():
        top, bias = name.split(".")[0], name.endswith("bias")
        if want[name].shape == w.shape and top not in ("blocks", "pair_mlp"):
            v = w  # embeddings, static tables, move vectors, the inner layers of the value head, biases of the output layers
        elif top in WRITE + HEADS:
            first = name.split(".")[1] == "0"
            v = w if bias or (first and top in WRITE) else read(w, c["d_move"] if first and top in MOVES else 0)
            if first or top in WRITE:
                v = copies(v, k)  # the hidden layer, or the body vector that it writes
        elif top == "blocks":
            if ".qkv." in name:  # rows: query, key, value; heads; numbers of a head
                v = w.view(3, heads * size, *w.shape[1:])
                v = torch.cat([v] * k, 1).reshape(3 * k * d, *w.shape[1:])
                v = v if bias else read(v)
            elif "_norm." in name:
                v = w  # one scale for all heads
            else:  # norm1, norm2, proj, both layers of the feed-forwards
                v = copies(w if w.ndim == 1 else read(w), k)
        elif top == "pair_mlp":
            v = w if name.split(".")[1] == "0" else torch.cat([w.view(layers, heads, *w.shape[1:])] * k, 1).reshape(layers * k * heads, *w.shape[1:])
        elif top in ("absent", "token_type_emb", "aux_opp_unseen"):
            v = copies(w, k, w.ndim - 1)
        elif name == "norm.weight":
            v = copies(w, k)
        else:  # value_head.0, aux_item, aux_ability, aux_tera, aux_unseen: they read the body and write numbers of their own
            assert re.fullmatch(r"(value_head\.0|aux_\w+)\.weight", name), name
            v = read(w)
        assert v.shape == want[name].shape, (name, tuple(v.shape), tuple(want[name].shape))
        out[name] = v
    new.load_state_dict(out)
    if getattr(net, "own_tera_visible", False):
        new.own_tera_visible = True
    return new


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--times", type=int, default=2)
    ap.add_argument("--noise", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    ck = torch.load(a.src, map_location="cpu", weights_only=False)
    wide = widen(net_from_checkpoint(ck), a.times, a.noise, a.seed)
    save(wide, a.dst, counters=ck["counters"])
    print(f"{sum(p.numel() for p in wide.parameters()):,} parameters, {ck['counters']['steps']:,} steps, sighted: {getattr(wide, 'own_tera_visible', False)}")
