"""A decision still running when its battle ends must not overlap the next battle's on the same host pipe (FPFREE, 2026-12-18: 375 crashed
decisions, replies split at pipe-buffer boundaries between two threads)."""
import asyncio
import threading
import time
from collections import defaultdict
from types import SimpleNamespace

import pytest

extplayer = pytest.importorskip("scripts.netv2_ledger.extplayer")


class SlowSearcher:
    def __init__(self):
        self.stats = {"crashes": 0}
        self.inside, self.most, self.guard = 0, 0, threading.Lock()

    def decide(self, stream, focal, username):
        with self.guard:
            self.inside += 1
            self.most = max(self.most, self.inside)
        time.sleep(0.05)
        with self.guard:
            self.inside -= 1
        return "move 1"


class Player(extplayer.HonestPlayer):
    username = "me"

    def __init__(self, searcher):  # no server: only what choose_move uses
        self.searcher, self.streams, self.stats, self.lock = searcher, defaultdict(list), searcher.stats, threading.Lock()


def test_decisions_of_one_player_never_overlap():
    searcher = SlowSearcher()
    player = Player(searcher)
    battles = [SimpleNamespace(player_role="p1", battle_tag=f"battle-{i}") for i in range(4)]

    async def run():
        return await asyncio.gather(*(player.choose_move(b) for b in battles))

    orders = asyncio.run(run())
    assert searcher.most == 1 and searcher.stats["crashes"] == 0
    assert all(o.message == "/choose move 1" for o in orders)
