"""The client of the Foul Play runs (extplayer.HonestPlayer): decisions never share the host pipe (FPFREE, 2026-12-18: 375 crashed decisions, replies split at
pipe-buffer boundaries between two threads), the server's clock bounds them (26 games lost on it), and a host that hangs costs neither the game nor the next decision."""
import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

extplayer = pytest.importorskip("scripts.netv2_ledger.extplayer")


class Proc:
    def __init__(self):
        self.dead = threading.Event()

    def kill(self):
        self.dead.set()

    def poll(self):
        return -9 if self.dead.is_set() else None

    def wait(self):
        self.dead.wait()


class SlowSearcher:
    """`hangs`: how many decisions wait for an answer that never comes; `fails`: how many raise."""

    def __init__(self, hangs=0, fails=0):
        self.stats = {"crashes": 0, "killed": 0, "skipped": 0, "no_clock": 0}
        self.inside, self.most, self.guard, self.hangs, self.fails, self.starts, self.seconds, self.raw = 0, 0, threading.Lock(), hangs, fails, 0, [], {}
        self.start()

    def start(self):
        self.proc, self.starts = Proc(), self.starts + 1

    def decide(self, stream, focal, username, seconds):
        self.seconds.append(seconds)
        with self.guard:
            self.inside += 1
            self.most = max(self.most, self.inside)
        self.raw["choice"] = "move 2"
        time.sleep(0.05)
        with self.guard:
            self.inside -= 1
        if self.hangs:
            self.hangs -= 1
            self.proc.dead.wait()
            raise RuntimeError("simulator host stopped")
        if self.fails:
            self.fails -= 1
            raise ValueError("half an answer")
        return "move 1"


class Player(extplayer.HonestPlayer):
    username = "me"

    def __init__(self, searcher):  # no server: only what choose_move uses
        self.prepare(searcher)

    def see(self, tag, left):
        self.asked[tag] = time.monotonic()
        self.clock[tag] = self.asked[tag], left


def battle(tag="battle-1", finished=False):
    return SimpleNamespace(player_role="p1", battle_tag=tag, finished=finished, turn=3)


def play(player, *battles):
    async def run():
        return [o.message for o in await asyncio.gather(*(player.choose_move(b) for b in battles))]
    return asyncio.run(run())


def test_decisions_of_one_player_never_overlap():
    player = Player(SlowSearcher())
    for i in range(4):
        player.see(f"battle-{i}", 300)
    assert play(player, *(battle(f"battle-{i}") for i in range(4))) == ["/choose move 1"] * 4
    assert player.searcher.most == 1 and not any(player.stats.values())


def test_nothing_is_searched_or_sent_for_a_finished_battle():
    """Codex R65: after `win`, a late "[Invalid choice]" makes poke-env ask for another decision in the old room."""
    player = Player(SlowSearcher())
    assert play(player, battle(finished=True)) == [""] and player.searcher.most == 0


def test_battle_that_ends_during_the_search_gets_no_message():
    class Ends(SlowSearcher):
        def decide(self, *args):
            b.finished = True
            return super().decide(*args)
    b, player = battle(), Player(Ends())
    player.see("battle-1", 300)
    assert play(player, b) == [""]


def test_a_hanging_host_costs_neither_the_game_nor_the_next_decision():
    player = Player(SlowSearcher(hangs=1))
    player.see("battle-1", 7)  # seven seconds left: it may wait for half of them
    t = time.monotonic()
    assert play(player, battle()) == ["/choose move 2"]  # the network's own choice
    assert time.monotonic() - t < 4 and player.stats["killed"] == 1
    player.see("battle-1", 300)
    assert play(player, battle()) == ["/choose move 1"] and player.searcher.starts == 2


def test_a_decision_that_never_got_the_host_is_skipped_and_kills_nothing():
    player = Player(SlowSearcher(hangs=1))
    player.choose_random_move = lambda b: SimpleNamespace(message="/choose random")
    player.see("battle-1", 8)  # hangs, and is given up after four seconds
    player.see("battle-2", 3)  # waits behind it for a second and a half
    assert play(player, battle("battle-1"), battle("battle-2")) == ["/choose move 2", "/choose random"]
    assert (player.stats["killed"], player.stats["skipped"], player.stats["crashes"]) == (1, 1, 0) and len(player.searcher.seconds) == 1


def test_a_failed_search_plays_the_networks_choice_on_a_fresh_host():
    player = Player(SlowSearcher(fails=1))
    for answer in ("/choose move 2", "/choose move 1"):
        player.see("battle-1", 300)
        assert play(player, battle()) == [answer]
    assert player.stats["crashes"] == 1 and player.searcher.starts == 2


def test_the_server_clock_sets_the_time():
    player = Player(SlowSearcher())
    player.see("battle-1", 56)
    play(player, battle())
    player.asked["battle-1"] = time.monotonic()  # a new request, and no word of the clock: the old reading does not count
    play(player, battle())
    assert player.searcher.seconds[0] == pytest.approx(10, abs=.2) and 3 < player.searcher.seconds[1] < 4 and player.stats["no_clock"] == 1
    assert extplayer.TIME_LEFT.match("Time left: 300 sec this turn | 300 sec total | 60 sec grace")[1] == "300"
    assert not extplayer.TIME_LEFT.match("someone has 120 seconds left.")


@pytest.mark.parametrize("overhead", [0.0, 2.0])
def test_the_bank_never_runs_out(overhead):
    """Showdown's rules: 10 s a turn (5 after turn 100, about 2.5 after 200) on a bank of at most 300, charged in steps of 5 s. Every decision takes all it may, and then some."""
    bank, least = 360, 360
    for turn in range(1, 1000):
        if turn > 1:
            bank = max(bank, min(bank + (10 if turn <= 100 else 5 if turn <= 200 else 5 * (turn % 2)), 300))
        bank -= 5 * int((extplayer.allowance(min(bank, 300)) + overhead) // 5)
        least = min(least, bank)
    assert least >= 10


class Server(Player):
    """Messages as they come from the server, handled by poke-env's rule: a battle's messages wait for each other, and a request is answered before the next one is read."""

    def __init__(self, searcher):
        self.sent, self.rooms, self.locks = [], {}, {}
        self.ps_client = SimpleNamespace(_handle_message=self.poke_env)
        super().__init__(searcher)

    async def poke_env(self, message):
        tag = message.split("\n")[0][1:]
        b = self.rooms.setdefault(tag, battle(tag))
        async with self.locks.setdefault(tag, asyncio.Lock()):
            if "|request|" in message:
                self.sent.append((await self.choose_move(b)).message)
            if "|win|" in message:
                b.finished = True

    def get(self, *messages, gap=.02):
        async def run():
            tasks = []
            for m in messages:
                tasks.append(asyncio.create_task(self.ps_client._handle_message(m)))
                await asyncio.sleep(gap)
            await asyncio.gather(*tasks)
        asyncio.run(run())


CLOCK = ">battle-1\n|inactive|Time left: {} sec this turn | {} sec total"


def test_the_clock_is_read_although_poke_env_holds_it_back():
    """Codex R66: the request keeps the battle's lock until it is answered, so its clock was read only afterwards, by every decision."""
    player = Server(SlowSearcher())
    player.get('>battle-1\n|request|{"active":[]}', CLOCK.format(56, 56))
    assert player.sent == ["/choose move 1"] and player.stats["no_clock"] == 0 and player.searcher.seconds[0] == pytest.approx(10, abs=.2)


def test_a_corrected_request_stays_on_the_same_clock():
    player = Server(SlowSearcher())
    player.get('>battle-1\n|request|{"active":[]}', CLOCK.format(10, 10), gap=.3)
    player.get('>battle-1\n|request|{"active":[],"update":true}')
    assert player.stats["no_clock"] == 0 and player.searcher.seconds[1] == pytest.approx(9.4 / 5, abs=.1)


def test_a_result_that_waits_behind_the_decision_is_seen():
    player = Server(SlowSearcher())
    player.get('>battle-1\n|request|{"active":[]}', CLOCK.format(56, 56), ">battle-1\n|win|me", gap=.01)
    assert player.sent == [""]


def test_a_missing_clock_counts_on_from_the_last_one():
    player = Server(SlowSearcher())
    player.get('>battle-1\n|request|{"active":[]}', CLOCK.format(5, 5))
    player.searcher.hangs, t = 1, time.monotonic()
    player.get('>battle-1\n|request|{"active":[]}')
    assert player.stats["no_clock"] == 1 and player.stats["killed"] == 1 and time.monotonic() - t < 2.5 and player.searcher.seconds[1] < 1


def test_a_corrected_request_with_no_time_left_is_answered_at_once():
    """Codex R67: five seconds on the clock, a trapped switch refused 4.8 s later. The server counts in steps of five: waiting another second loses the game."""
    player = Player(SlowSearcher(hangs=1))
    player.see("battle-1", 5)
    when, left = player.clock["battle-1"]
    player.clock["battle-1"] = when - 4.8, left
    player.same.add("battle-1")
    t = time.monotonic()
    assert play(player, battle())[0].startswith("/choose ")
    assert time.monotonic() - t < .2
