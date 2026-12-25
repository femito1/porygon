"""The arena client with a network per arm: a battle's search and its raw fallback use the network of the same arm."""
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("websockets")
from scripts.pkmnbot import arena  # noqa: E402
from scripts.pkmnbot.arms import pick  # noqa: E402


def player(monkeypatch, used):
    p = arena.ArenaPlayer.__new__(arena.ArenaPlayer)
    p.searches, p.trial, p.share, p.rng = {a: SimpleNamespace(raw=f"net of {a}") for a in ("live", "sight")}, "trial-3", 1.0, arena.np.random.default_rng(0)
    monkeypatch.setattr(arena, "policy_probs", lambda net, battle, t: (used.append(net), (arena.np.array([1.0]), arena.np.array([1])))[1])
    monkeypatch.setattr(arena.SinglesEnv, "action_to_order", staticmethod(lambda *a, **k: SimpleNamespace(message="/choose move 1")))
    return p


def test_raw_fallback_uses_the_network_of_the_battles_arm(monkeypatch):
    used, tags = [], [f"battle-gen9randombattle-{i}" for i in range(1000, 1040)]
    p = player(monkeypatch, used)
    for tag in tags:
        assert p.raw_order(SimpleNamespace(battle_tag=tag)) == "/choose move 1"
    want = [f"net of {pick('trial-3', ('sight', 'live'), tag)}" for tag in tags]
    assert used == want and len(set(want)) == 2


def test_each_arm_loads_its_own_network(monkeypatch, tmp_path):
    (tmp_path / "live.pt").write_bytes(b"live"), (tmp_path / "sight.pt").write_bytes(b"sight")
    made = {}

    class Fake:
        def __init__(self, net, seed, deep=None):
            self.net = net
            made[net.name] = deep

    monkeypatch.setattr(arena, "load", lambda path, device: SimpleNamespace(name=path.name, device=device, own_tera_visible=path.name == "sight.pt"))
    monkeypatch.setattr(arena, "Search", Fake)
    monkeypatch.setattr(arena, "credentials", lambda: ("bot", "token"))
    monkeypatch.setattr(arena, "Session", lambda searches, *a: SimpleNamespace(run=lambda: made.update(arms={k: v.net.name for k, v in searches.items()})))
    monkeypatch.setattr(arena.asyncio, "run", lambda x: 0)
    monkeypatch.setattr(sys, "argv", ["arena", str(tmp_path / "live.pt"), "--trial", "trial-3", "--arms",
                                      '{"live": {"worlds": 64}, "sight": {"worlds": 64, "net": "%s"}}' % (tmp_path / "sight.pt")])
    assert arena.main() == 0
    assert made["arms"] == {"live": "live.pt", "sight": "sight.pt"} and made["live.pt"] == made["sight.pt"] == {"worlds": 64}  # "net" does not reach the search
