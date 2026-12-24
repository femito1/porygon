"""python -m pytest -q scripts/netv2_size/test_widen.py : the wide network plays the same, the copies come apart in training, and its size is the measured one."""
import numpy as np
import torch
from porygon.v2.model import Net, load, obs_to_tensors, save
from porygon.v2.synthetic import synthetic_obs
from scripts.netv2_size.widen import widen


def small(**cfg):
    torch.manual_seed(1)
    net = Net(9, **{"d_model": 32, "n_heads": 4, "n_layers": 2, "ffn_mult": 1, **cfg})
    with torch.no_grad():
        for p in net.parameters():
            p += .02 * torch.randn_like(p)  # no layer left at zero: every path counts
    return net.eval()


def batch(n=64):
    x = synthetic_obs(9, n, 6, np.random.default_rng(3))
    x = {k: torch.from_numpy(np.asarray(v)) for k, v in x.items()}
    return {k: v.long() if not v.is_floating_point() else v for k, v in x.items()} | {"drop_seed": torch.arange(1, n + 1)}


def flat(out):
    return {k: v for k, v in {**out, **out["aux"]}.items() if torch.is_tensor(v)}


def test_same_play():
    x = batch()
    for k in (2, 3):
        net = small()
        with torch.no_grad():
            a, b = flat(net(x)), flat(widen(net, k)(x))
        for name in a:
            assert torch.allclose(a[name].float(), b[name].float(), atol=2e-4, rtol=2e-4), (k, name, (a[name].float() - b[name].float()).abs().max())
        assert a["logits"][a["logits"] > -1e30].std() > 0


def test_copies_come_apart():
    x, wide = batch(), widen(small(), 2)
    opt = torch.optim.AdamW(wide.parameters(), lr=1e-3)
    for _ in range(5):
        out = wide.train()(x)
        opt.zero_grad()
        (out["win_logit"].square().mean() + out["logits"].clamp_min(-20).square().mean()).backward()
        opt.step()
    w = wide.absent.detach()
    assert (w[:, :32] - w[:, 32:]).abs().max() > 1e-4
    plain = widen(small(), 2, noise=0.0)  # without the noise they never would
    opt = torch.optim.AdamW(plain.parameters(), lr=1e-3)
    out = plain.train()(x)
    out["win_logit"].square().mean().backward()
    opt.step()
    w = plain.absent.detach()
    assert (w[:, :32] - w[:, 32:]).abs().max() < 1e-6


def test_file_and_size(tmp_path):
    net = small()
    net.own_tera_visible = True
    save(widen(net), tmp_path / "w.pt")
    assert load(tmp_path / "w.pt").own_tera_visible
    assert sum(p.numel() for p in widen(Net(9, n_layers=4, ffn_mult=1)).parameters()) == 19_499_833 + 800  # the size timed in docs/netv2/bignet-mb/a16-bs2048.jsonl had 8 heads of 64; here 16 of 32, so that a head stays what it was
