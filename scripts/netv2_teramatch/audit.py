"""The new inputs on real decisions, before any training: how often each half is there and why not, that no Tera distribution is cut off, that the upgraded network gives the very same numbers, and that all ways to
compute it agree.

    python -m scripts.netv2_teramatch.audit CHECKPOINT.pt [--rows 6000] [--device cpu] [--loud 1]"""
import argparse
import copy
import time

import numpy as np
import torch

from porygon.fastenv import FastEnv
from porygon.fastenv_v2 import FastCollector
from porygon.v2.damage import MAX_TERA
from porygon.v2.model import batch_to_tensors, model_keys, net_from_checkpoint
from porygon.v2.stacked import OppStack
from porygon.v2.workers import Packer
from scripts.netv2_teramatch.upgrade import upgrade


def positions(net, rows, seed, device):
    """Observations of `rows` decisions of the network against itself (temperature 1), as the trainer sees them."""
    kept, n = [], 0
    rng = np.random.default_rng(seed)

    def act(batch):
        nonlocal n
        with torch.no_grad():
            p = torch.softmax(net(batch_to_tensors(batch, device, keys=model_keys(9)), aux=False)["logits"].float(), -1).cpu().numpy().astype(np.float64)
        kept.append({k: batch[k].copy() for k in model_keys(9)})
        n += len(p)
        a = np.array([rng.choice(p.shape[1], p=q / q.sum()) for q in p])
        return a, np.zeros(len(a)), np.zeros(len(a), np.float32), p.astype(np.float32)
    env = FastEnv("gen9randombattle", 2, 24, seed=seed, encoder="v2", shaping=(0, 0, 0), own_tera=True)
    try:
        col = FastCollector(env, Packer(9), act, seed=seed, id_dropout=False)
        while n < rows:
            col.step()
    finally:
        env.close()
    return {k: np.concatenate([b[k] for b in kept])[:rows] for k in kept[0]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--rows", type=int, default=6000)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=9123190)
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    old = net_from_checkpoint(ck, a.device).eval()
    new = net_from_checkpoint(upgrade(ck, 9123100), a.device).eval()
    t0 = time.time()
    ob = positions(old, a.rows, a.seed, a.device)
    print(f"{a.rows} decisions of {ck['counters']['steps']:,} steps' network against itself in {time.time() - t0:.0f} s")
    loud = copy.deepcopy(new)
    with torch.no_grad():
        torch.manual_seed(1)
        loud.matchup_mlp[-1].weight.normal_(std=0.2)
        loud.matchup_mlp[-1].bias.normal_(std=0.2)
    masks, same, worst, feats, moved = {}, True, {}, [], 0.0
    plain = lambda t, net: net(t, aux=False)["logits"]  # noqa: E731
    calc = new.damage._tera_masks
    seen = []
    new.damage._tera_masks = lambda *x: seen.append(calc(*x)) or seen[-1]
    with torch.no_grad():
        for b in range(0, a.rows, 500):
            t = batch_to_tensors({k: v[b:b + 500] for k, v in ob.items()}, a.device)
            x, y = old(t), new(t)
            same &= torch.equal(x["logits"], y["logits"]) and torch.equal(x["value"], y["value"])
            feats.append(new.damage_features(t)["tera_matchups"].cpu())
            if b >= 2000:
                continue
            legal = t["action_mask"] > 0
            ref = plain(t, loud)
            moved = max(moved, float((ref - x["logits"])[legal].abs().max()))
            untrimmed = copy.deepcopy(loud)
            untrimmed.damage.trim, untrimmed.cfg["trim_moves"] = False, False
            cut = {k: v[:77] for k, v in t.items()}
            other = {"features computed first": loud(t, dmg=loud.damage_features(t), aux=False)["logits"], "nothing trimmed": plain(t, untrimmed),
                     "stacked": OppStack(loud).logits([loud], [{k: v[b:b + 500] for k, v in ob.items()}])[0][0].to(a.device)}
            for k, v in other.items():
                worst[k] = max(worst.get(k, 0.0), float((v - ref)[legal].abs().max()))
            worst["smaller batch"] = max(worst.get("smaller batch", 0.0), float((plain(cut, loud) - ref[:77])[legal[:77]].abs().max()))
    for m in seen[::2]:  # damage_features ran twice for each part
        for k, v in m.items():
            if v.dtype == torch.bool or k == "n_types":
                masks.setdefault(k, []).append(v.cpu())
    m = {k: torch.cat(v) for k, v in masks.items()}
    f = torch.cat(feats)
    print(f"upgraded network: {'the same logits and values to the last bit' if same else 'DIFFERENT NUMBERS'} on all {a.rows}")
    print("with a random new projection (it changes legal logits by up to {:.2f}), largest difference to the plain way: ".format(moved) + ", ".join(f"{k} {v:.1e}" for k, v in worst.items()))
    n = m["n_types"]
    print(f"Tera types the opponent's active can still have, share of decisions: " + ", ".join(f"{k}: {(n == k).float().mean():.1%}" for k in range(int(n.max()) + 1)) + f"; more than {MAX_TERA}: {int((n > MAX_TERA).sum())}")
    pos = m["position"]
    print(f"a normal position (both actives alive, a real choice): {pos.float().mean():.1%}; of these, share for which each condition holds: "
          + ", ".join(f"{k} {m[k][pos].float().mean():.1%}" for k in ("no_gravity", "own_tera", "own_form", "opp_tera", "opp_form", "opp_types", "own_no_ironball", "opp_no_ironball", "own_not_stellar", "opp_not_stellar", "threat")))
    print(f"decisions with incoming features {(f[..., 14].amax(1) > 0).float().mean():.1%}, outgoing {(f[..., 15].amax(1) > 0).float().mean():.1%}, either {(f[..., 14:].amax((1, 2)) > 0).float().mean():.1%}")
    inc, out = f[f[..., 14] > 0], f[f[..., 15] > 0]
    change = (inc[:, 0] - inc[:, 4])
    print(f"their best attack takes on average {2 * inc[:, 0].mean():.0%} of our HP now and {2 * inc[:, 4].mean():.0%} after our Tera; our Tera changes it by more than 10 points in {(2 * change.abs() > .1).float().mean():.0%} of the cases; "
          f"our move loses on average {2 * out[:, 12].mean():.0%} of their HP to a possible Tera, more than 10 points in {(2 * out[:, 12] > .1).float().mean():.0%}")
    assert torch.isfinite(f).all() and f.min() >= 0 and f.max() <= 1 + 1e-6 and same
    assert max(worst.values()) <= 1e-5, "the ways to compute it differ by more than 1e-5"
    print("ACCEPTED: finite, within 0..1, and all ways to compute it within 1e-5")


if __name__ == "__main__":
    main()
