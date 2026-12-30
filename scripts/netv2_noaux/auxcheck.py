"""The trainer as it is, with one check at its first minibatch (rehearsal only): python -m scripts.netv2_noaux.auxcheck THE TRAINER'S ARGUMENTS
On the same real decisions, by the trainer's own losses: the gradient of the whole loss with the side tasks at weight 0 must be that of the loss without them, for every parameter; with weight 0.1 it must differ; and what the
trainer itself has gathered when it clips must be exactly 0 in the parameters that only the side tasks reach. How large their share would be is printed too."""
import sys

import torch

from porygon.v2 import train

real_aux, real_clip, seen = train.aux_losses, torch.nn.utils.clip_grad_norm_, {}


def norm(g):
    return sum(float(x.double().square().sum()) for x in g if x is not None) ** 0.5


def diff(x, y):
    return norm([(0 if p is None else p) - (0 if q is None else q) for p, q in zip(x, y) if p is not None or q is not None])


def aux(out, mb, m):
    loss = real_aux(out, mb, m)
    if "only" not in seen:
        f = sys._getframe(1).f_locals  # the trainer's update function: its network, losses and weights as they are at this minibatch
        net, L, a = f["net"], f["L"], f["args"]
        assert not f["heads_only"], "a critic warm-up"
        rest = L["pg"] - (a.ent_coef if f["ent_coef"] is None else f["ent_coef"]) * L["ent"] + a.zero_avoid_coef * L["za"] + a.vf_coef * L["vf"] + f["anchor_coef"] * L["kla"]
        named = [(n, p) for n, p in net.named_parameters() if p.requires_grad]
        g = lambda x: torch.autograd.grad(x, [p for _, p in named], retain_graph=True, allow_unused=True)  # noqa: E731
        plain, again, zero, tenth = g(rest), g(rest), g(rest + 0.0 * loss), g(rest + 0.1 * loss)
        side = [n for (n, _), q in zip(named, plain) if q is None]
        noise, off, on = diff(plain, again), diff(plain, zero), diff(plain, tenth)
        trunk = [(p, t - p) for p, t in zip(plain, tenth) if p is not None]
        size, more = norm([p for p, _ in trunk]), norm([t for _, t in trunk])
        cos = sum(float((p.double() * t.double()).sum()) for p, t in trunk) / max(1e-30, size * more)
        assert side and sorted(side) == sorted(n for n, _ in net.named_parameters() if n.startswith("aux_")), side
        assert off <= 2 * noise + 1e-6 * size and on > 1e-3 * size, ("weight 0 leaves a gradient, or weight 0.1 none", noise, off, on, size)
        seen.update(only=side, net=net, coef=a.aux_coef)
        print(f"AUXCHECK minibatch of {len(out['logits'])}: gradient of the loss without side tasks {size:.4g}; the difference with weight 0: {off:.2g} (the same computed twice: {noise:.2g}); with weight 0.1: {on:.4g}, "
              f"of it in the shared network {more:.4g}, cosine to the rest there {cos:+.3f}; {len(side)} parameters are the side tasks' alone", flush=True)
    return loss


def clip(params, *a, **k):
    if "only" in seen and "done" not in seen:
        bad = [n for n, p in seen["net"].named_parameters() if n in seen["only"] and p.grad is not None and float(p.grad.abs().max()) != 0]
        assert seen["coef"] == 0 and not bad, ("the trainer gathered a gradient of the side tasks", seen["coef"], bad)
        seen["done"] = True
        print("AUXCHECK passed: the trainer's own gradient is exactly 0 in the side tasks' parameters", flush=True)
    return real_clip(params, *a, **k)


def main(argv=None):
    seen.clear()
    train.aux_losses, torch.nn.utils.clip_grad_norm_ = aux, clip
    try:
        train.main(sys.argv[1:] if argv is None else argv)
    finally:
        train.aux_losses, torch.nn.utils.clip_grad_norm_ = real_aux, real_clip
    assert "done" in seen, "no minibatch was checked"


if __name__ == "__main__":
    main()
