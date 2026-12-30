"""The small network that foresees part of the luck (scripts/netv2_foresee): it never sees the learner's own move or what comes after, and the measurement stays the one of scripts/netv2_pairgrad."""
import itertools
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.netv2_foresee import foresee  # noqa: E402
from scripts.netv2_pairgrad import screen  # noqa: E402


def test_the_fit_finds_what_can_be_foreseen(tmp_path):
    g = np.random.default_rng(0)
    for k in range(2):
        x = g.normal(size=(12000, 20)).astype(np.float16)
        w = g.uniform(0, 2, 12000).astype(np.float32)
        np.savez(tmp_path / f"part-{k:02d}.npz", x=x, y=(np.sin(x[:, 0]) + 0.5 * x[:, 1] + g.normal(size=12000)).astype(np.float32), w=w)
    foresee.fit(SimpleNamespace(out=tmp_path, parts=2, device="cpu"))
    z = torch.load(tmp_path / "B.pt")
    b = foresee.Predictor(z["n"])
    b.load_state_dict(z["state"])
    x = torch.randn(4000, 20)
    want = torch.sin(x[:, 0]) + 0.5 * x[:, 1]
    assert z["decisions"] == 24000 and ((b(x).detach() - want) ** 2).mean() < 0.15 * want.var()


def test_places():
    from porygon.v2.spec import TERA_OFFSET
    assert [foresee.place(a) for a in [*range(10), *range(TERA_OFFSET, TERA_OFFSET + 4)]] == list(range(14))


@pytest.mark.skipif(not (ROOT / "pokemon-showdown/dist/sim").exists() or not shutil.which("node"), reason="no built Showdown")
def test_on_real_battles(tmp_path, monkeypatch):
    from porygon.v2.model import Net, save
    pool = tmp_path / "pool"
    (pool / "frozen").mkdir(parents=True)
    small = dict(d_model=16, n_layers=1, n_heads=2, ffn_mult=2, d_move=8, d_species=8, d_move_emb=8, d_item=4, d_ability=4, d_type=4, pair_hidden=4, value_hidden=16)
    for k, f in enumerate((tmp_path / "me.pt", pool / "001.pt", pool / "frozen/a.pt")):
        torch.manual_seed(k)
        n = Net(9, use_damage=True, **small)
        if k != 2:
            n.own_tera_visible = True
        save(n, f)
    monkeypatch.setattr(screen, "NEED", 90)
    real, seen, play = screen.Nets.draw, [], foresee.play
    monkeypatch.setattr(foresee, "play", lambda *a: (seen.append(play(*a)), seen[-1])[1])

    def go(*args):
        foes = itertools.cycle(["bot:heuristic", "001.pt", "frozen/a.pt", "self", "bot:max_power"])
        monkeypatch.setattr(screen.Nets, "draw", lambda self, g: (real(self, g), next(foes))[1])
        monkeypatch.setattr(sys, "argv", ["foresee", *args, "--net", str(tmp_path / "me.pt"), "--pool", str(pool), "--out", str(tmp_path / "out"), "--device", "cpu", "--battles", "5"])
        foresee.main()
    monkeypatch.setattr(foresee, "rows_of", (lambda f: lambda made: f(made))(foresee.rows_of))
    go("games", "--part", "0", "--size", "150")
    p = np.load(tmp_path / "out/part-00.npz")
    d = 16
    assert p["x"].shape == (150, 4 * d + 2 + 14 + 14 + d) and np.isfinite(p["x"]).all() and (p["w"] >= 0).all()
    q, sent = p["x"][:, 4 * d + 2:4 * d + 16], p["x"][:, 4 * d + 16:4 * d + 30]
    assert np.allclose(q.sum(1), 1, atol=1e-2) and (sent.sum(1) == 1).all()
    kinds = {}
    for made in seen:
        for b in made.values():
            for t in itertools.chain(*b["turns"].values()):
                kinds.setdefault(b["foe"], []).append(t["x"] is not None)
                assert t["drop"] > 0
    assert not any(kinds["bot:heuristic"]) and all(any(kinds[f]) for f in ("self", "001.pt", "frozen/a.pt"))
    foresee.fit(SimpleNamespace(out=tmp_path / "out", parts=1, device="cpu"))
    go("screen", "--pair", "0")
    x = np.load(tmp_path / "out/pair-000.npz")
    s = json.loads(str(x["stats"]))
    assert s["decisions"] == 180 and 30 < s["used"] < 180 and not s["cut"] and (x["B"][~x["used"]] == 0).all() and np.abs(x["B"][x["used"]]).max() > 0
    # with B = 0 everywhere both gradients are the same one
    z = torch.load(tmp_path / "out/B.pt")
    z["state"]["net.4.weight"].zero_(), z["state"]["net.4.bias"].zero_()
    torch.save(z, tmp_path / "out/B.pt")
    (tmp_path / "out/pair-000.npz").unlink()
    go("screen", "--pair", "0")
    y = np.load(tmp_path / "out/pair-000.npz")
    assert np.array_equal(y["whole"], x["whole"]) and y["dist"][0] == pytest.approx(x["dist"][0], rel=1e-6) and y["dist"][1] == pytest.approx(y["dist"][0], rel=1e-6)
