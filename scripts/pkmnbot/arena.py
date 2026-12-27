"""Porygon on pkmn.bot (https://pkmn.bot/llms.txt): stay online and play every Gen 9 random battle the arena starts.

Player: the honest one-turn search (scripts/netv2_ledger/extplayer.py), or with --deep JSON the playout search (deepplayer.py) with those settings.
With --share X too, a randomised comparison: the playout search plays that share of the battles, the one-turn search the others (TRIAL-PREREG.md).
Or --trial NAME --arms '{"mix": {...}, "free": {...}}': equal shares for any searches, each with its own DeepSearcher settings (null: the one-turn search).
With --lanes N the searches run in N worker processes (lanes.py): for several battles at a time, as many as the bot's account on pkmn.bot allows.
If the search fails or is slow, the raw network moves.
ARENA_ENV names a private file (mode 600, outside the repository) with ARENA_BOT_NAME=... and ARENA_BOT_TOKEN=...; the token is never
printed nor put in the environment of a process. With a token that starts with pka_fake, ARENA_WS points
a test at mock_arena.py.

SIGTERM or SIGINT: take no new battle (/cancelsearch), finish the current one, exit 0 once the arena confirms both. A second signal quits at
once. Exit 3 means restarting cannot help: the login was refused, or another process logged in as the bot (close code 4001). run.sh restarts
on anything else."""
from __future__ import annotations

import argparse
import asyncio
import copy
import gzip
import hashlib
import json
import os
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from types import SimpleNamespace

os.environ["WEBSOCKETS_MAX_REDIRECTS"] = "1"  # read when websockets is imported; 1 = the first handshake only: the token must not follow a redirect to another host

import numpy as np
import websockets.asyncio.client
from poke_env import AccountConfiguration, ServerConfiguration
from poke_env.player import Player
from poke_env.ps_client import ps_client
from porygon.v2.model import load
from porygon.v2.player import policy_probs
from scripts.netv2_ledger.deepplayer import DeepSearcher
from scripts.netv2_ledger.extplayer import HonestPlayer, HonestSearcher, RawOrder
from scripts.pkmnbot.arms import pick
from scripts.pkmnbot.lanes import Arm, Lanes

from poke_env.environment import SinglesEnv

assert websockets.asyncio.client.MAX_REDIRECTS == 1
ps_client.ws = SimpleNamespace(connect=partial(ps_client.ws.connect, close_timeout=3))  # poke-env leaves 10 s to a dead connection
FORMAT = "gen9randombattle"
FINAL = 3  # exit code: do not restart
SEARCH_S, REPLAY_S, RAW_S = 32.0, 6.0, 6.0  # seconds for the search (right after a reconnect: the clock has been running), then the raw network; the arena gives 45 for a decision
WRITER = ThreadPoolExecutor(max_workers=1)  # a slow shared disk must not block the connection
BACKLOG: list[str] = []  # results not yet in the file; touched by WRITER alone


def say(text: str) -> None:
    try:
        print(f"{time.strftime('%FT%TZ', time.gmtime())} {text}", flush=True)
    except OSError:
        pass  # a full disk must not cost a battle


class Search:
    """The searcher and its Node host, shared by the players of successive connections. One search at a time; a stuck one is killed."""

    def __init__(self, net, seed: int, deep: dict | None = None):
        self.net, self.seed, self.lock, self.deep = net, seed, threading.Lock(), deep
        self.stats, self.searcher, self.owner, self.guard = None, None, None, threading.Lock()
        self.raw = net if next(net.parameters()).device.type == "cpu" else copy.deepcopy(net).cpu()  # the fallback does not wait for the graphics card
        self.start()
        self.stats = self.searcher.stats

    def start(self) -> None:
        kind = HonestSearcher if self.deep is None else DeepSearcher
        self.searcher = kind.__new__(kind)  # known before its host answers, so that abort() reaches a stuck start
        self.searcher.__init__(self.net, seed=self.seed, **(self.deep or {}))
        if self.stats is not None:
            self.searcher.stats = self.stats

    def decide(self, stream, focal, username, owner, seconds) -> str:
        if not self.lock.acquire(timeout=.3 * seconds):
            raise RuntimeError("another search is running")
        with self.guard:
            self.owner = owner
        try:
            if not hasattr(self.searcher, "host") or self.searcher.proc.poll() is not None:
                self.seed += 1
                self.start()
            return self.searcher.decide(stream, focal, username, *([seconds] if self.deep is not None else []))
        except Exception:
            self.kill()  # its pipe may hold half an answer: the next decision starts a fresh host
            self.searcher.proc.wait()
            raise
        finally:
            with self.guard:
                self.owner = None
            self.lock.release()

    def kill(self) -> None:
        if (proc := getattr(self.searcher, "proc", None)) is not None:
            proc.kill()

    def abort(self, owner=None) -> None:
        """End the running search (of `owner` only, if given): its next call to the host fails."""
        with self.guard:  # the search cannot change hands in between
            if self.owner is not None and owner in (None, self.owner):
                self.kill()


class ArenaPlayer(HonestPlayer):
    """HonestPlayer for the arena: answers carry their request's id, and a failed search is replaced by the raw network."""

    def __init__(self, searches: dict[str, Search], share: float, trial: str | None, results: Path, started, resumed: set[str], **kwargs):
        super().__init__(next(iter(searches.values())).searcher, battle_format=FORMAT, max_concurrent_battles=5, log_level=30,
                         open_timeout=6, ping_interval=8, ping_timeout=8, **kwargs)
        self.searches, self.share, self.trial, self.results, self.rng = searches, share, trial, results, np.random.default_rng()
        self.started, self.hurry = started, resumed  # hurry: battles whose clock was running while we were away, until their first decision
        self.refused: dict[tuple[str, int], int] = {}  # (battle, request) -> choices the arena called invalid
        self.slowest: dict[str, float] = {}
        self.foes: dict[str, str] = {}
        self.decided: set[str] = set()  # battles in which this connection has answered
        self.record: dict[str, list] = {}  # (seconds, message) as received, and our answers: to replay a game offline

    async def _handle_battle_message(self, split_messages):
        tag = split_messages[0][0].lstrip(">").strip()
        if len(split_messages) > 1 and len(split_messages[1]) > 1 and split_messages[1][1] == "init":
            self.streams.pop(tag, None)  # the whole battle so far follows
            self.record.pop(tag, None)
            say(f"{tag} starts")
            self.started(tag)
        elif tag not in self._battles and tag not in self.record:
            return  # something after the end of a battle: poke-env would wait for that battle for ever
        self.record.setdefault(tag, []).append((round(time.time(), 3), "\n".join("|".join(m) for m in split_messages)))
        keep = [split_messages[0]]
        for m in split_messages[1:]:
            if len(m) > 1 and m[1] == "title":
                continue  # poke-env stops reading the message if the title is not "A vs. B"
            if len(m) > 3 and m[1] == "player" and m[3] and m[3] != self.username:
                self.foes[tag] = m[3]
            if len(m) > 2 and m[1] == "error":
                say(f"{tag} {'|'.join(m[1:])}")
                if "nothing for you to choose" in m[2] or "too late" in m[2].lower():
                    continue  # not a question: the newer request, if any, is answered on its own
                if m[2].startswith("[Invalid choice]") and (b := self._battles.get(tag)) is not None:
                    key = (tag, self.rqid(b))
                    self.refused[key] = self.refused.get(key, 0) + 1
                    if self.refused[key] <= 2:  # the raw network, then the default choice; after that the arena's clock chooses
                        order = await self.choose_move(b)
                        await self.ps_client.send_message(order.message, tag)
                    continue  # poke-env's own retry may answer without the request's id
            keep.append(m)
        if len(keep) > 1:
            await super()._handle_battle_message(keep)

    def arm(self, tag: str) -> str:
        """Which search plays this battle: fixed by its number alone, so also after a reconnect or a restart."""
        if len(self.searches) == 1:
            return next(iter(self.searches))
        if self.trial:
            return pick(self.trial, self.searches, tag)
        return "deep" if int(hashlib.sha256(f"trial-1 {tag}".encode()).hexdigest()[:8], 16) < self.share * 2 ** 32 else "one"

    @staticmethod
    def rqid(battle) -> int:
        return (battle._last_request or {}).get("rqid", 0)

    def raw_order(self, battle) -> str:
        probs, mask = policy_probs(self.searches[self.arm(battle.battle_tag)].raw, battle, 0.5)  # the network of the battle's own arm
        if not (mask > 0).any():
            return Player.choose_random_move(battle).message
        return SinglesEnv.action_to_order(np.int64(self.rng.choice(len(probs), p=probs)), battle, strict=False).message

    async def choose_move(self, battle):
        tag, rqid, t0 = battle.battle_tag, self.rqid(battle), time.monotonic()
        search = self.searches[self.arm(tag)]
        refused = self.refused.get((tag, rqid), 0)
        message, budget = None, REPLAY_S if tag in self.hurry else SEARCH_S
        self.hurry.discard(tag)
        self.decided.add(tag)
        if refused == 0:
            focal = 0 if battle.player_role == "p1" else 1
            try:
                message = "/choose " + await asyncio.wait_for(
                    asyncio.to_thread(search.decide, list(self.streams[tag]), focal, self.username, (tag, rqid), .6 * budget), budget)
            except Exception as e:  # noqa: BLE001 - never stall the clock
                search.abort((tag, rqid))
                search.stats["crashes"] += 1
                say(f"{tag} turn {battle.turn}: search failed, the raw network moves: {type(e).__name__} {str(e)[:300]}")
        if message is None and refused < 2:
            try:
                message = await asyncio.wait_for(asyncio.to_thread(self.raw_order, battle), RAW_S)
            except Exception as e:  # noqa: BLE001
                say(f"{tag} turn {battle.turn}: the raw network failed too: {e!r}")
        if message is None:
            message = "/choose default"
        self.slowest[tag] = max(self.slowest.get(tag, 0.0), time.monotonic() - t0)
        self.record.setdefault(tag, []).append((round(time.time(), 3), f"ANSWER {message}|{rqid}"))
        return RawOrder(message.removeprefix("/choose ") + (f"|{rqid}" if rqid else ""))

    def _battle_finished_callback(self, battle):
        tag, foe = battle.battle_tag, self.foes.pop(battle.battle_tag, None)
        search = self.searches[arm := self.arm(tag)]
        outcome = "win" if battle.won else "tie" if battle.won is None else "loss"
        record = {"time": int(time.time()), "battle": tag, **({"trial": self.trial} if self.trial else {}), "arm": arm, "opponent": foe, "outcome": outcome, "turns": battle.turn,
                  "slowest_s": round(self.slowest.pop(tag, 0.0), 2), "search_totals": dict(search.stats),
                  **({"why": dict(search.searcher.why.most_common(8))} if hasattr(search.searcher, "why") else {})}
        say(f"{tag} [{arm}] {outcome} against {foe} in {battle.turn} turns, slowest decision {record['slowest_s']} s")
        self.streams.pop(tag, None)
        self.decided.discard(tag)
        self.refused = {k: n for k, n in self.refused.items() if k[0] != tag}
        self._battles.pop(tag, None)  # a poke-env battle keeps every observation: hundreds of MB a day
        WRITER.submit(self.write, json.dumps(record) + "\n", tag, self.record.pop(tag, []))

    def write(self, line: str, tag: str, record: list) -> None:
        try:
            folder = self.results.parent / "streams"
            folder.mkdir(exist_ok=True)
            with gzip.open(folder / f"{tag}.json.gz", "wt") as f:
                json.dump(record, f)
        except OSError as e:
            say(f"{tag}: record not saved ({e})")
        BACKLOG.append(line)
        try:  # lines that a full disk refused go with the next battle's
            with self.results.open("a") as f:
                f.write("".join(BACKLOG))
            BACKLOG.clear()
        except OSError as e:
            say(f"{len(BACKLOG)} results wait for the disk ({e}): {line.strip()}")


class Session:
    """One connection after another, until told to stop."""

    def __init__(self, searches: dict[str, Search], share: float, trial: str | None, name: str, token: str, results: Path, check: bool, close=lambda: None):
        self.searches, self.share, self.trial, self.name, self.token, self.results = searches, share, trial, name, token, results
        self.check, self.close = check, close  # close: end what this process has started, before it quits at once
        self.stopping, self.games, self.client, self.loop = check, {}, None, None  # games: the last list the arena sent, and battles begun since
        self.stopped = time.monotonic()
        self.draining = self.finished = False  # the arena starts nothing new; ... and nothing is left to play
        self.refusal = ""

    def connect(self) -> ArenaPlayer:
        player = ArenaPlayer(self.searches, self.share, self.trial, self.results, start_listening=False,
                             started=lambda tag: self.games.setdefault(tag, ""), resumed=set(self.games) if self.client is not None else set(),
                             account_configuration=AccountConfiguration(self.name, None),
                             server_configuration=ServerConfiguration(server(self.token), "https://pkmn.bot/action.php?"))
        client = player.ps_client
        del client.logger.handlers[:-1]  # poke-env adds one per player
        handle = client._handle_message
        self.draining, self.refusal, listed = False, "", False  # a new login undoes /cancelsearch

        async def leave_when_over() -> None:  # the last list of games and the answer to /cancelsearch come in either order
            if self.over():
                await asyncio.sleep(5 if self.check else 1)  # time for the arena's last notices
                if self.over():
                    self.finished = True
                    await client.websocket.close()

        async def hooked(message: str):
            nonlocal listed
            if message.startswith("|nametaken|"):
                self.refusal = message
                say(message)
                await client.websocket.close()
                return
            if message.startswith("|popup|"):
                say(message)
                self.draining |= "starts nothing new for" in message  # the answer to /cancelsearch, or the owner's pause
                await leave_when_over()
                return
            if message.startswith("|updatesearch|"):
                self.games = json.loads(message.split("|", 2)[2]).get("games") or {}
                if not listed:  # battles that were on before this login, also those that this process did not know of: their clocks have been running
                    listed = True
                    player.hurry |= {tag.lstrip(">") for tag in self.games if tag not in player.decided}
                await leave_when_over()
                return
            await handle(message)
            if message.startswith(f"|updateuser| {self.name}|1|"):
                say(f"logged in as {self.name}")

        async def log_in(split_message):  # the token itself, on the open encrypted connection: no web request that could be redirected
            await client.send_message(f"/trn {self.name},0,{self.token}")
        client._handle_message, client.log_in = hooked, log_in
        self.client, self.loop = client, client.loop
        return player

    def over(self) -> bool:
        return self.stopping and self.draining and self.games == {}

    def stop(self, *_):
        if self.stopping:
            if time.monotonic() - self.stopped < 3:  # one Ctrl-C arrives twice: from the terminal and from run.sh
                return
            say("second signal: quitting now")
            self.close()
            os._exit(1)
        self.stopping, self.stopped = True, time.monotonic()
        say("stopping: no new battle, the current one is played to its end")

    async def ask_to_stop(self) -> None:
        """/cancelsearch until the arena acknowledges it."""
        while True:
            if self.stopping and not self.draining and self.client is not None and self.client.logged_in.is_set():
                asyncio.run_coroutine_threadsafe(self.client.send_message("/cancelsearch"), self.loop)
                await asyncio.sleep(4)
            await asyncio.sleep(.2)

    async def run(self) -> int:
        for s in (signal.SIGTERM, signal.SIGINT):
            asyncio.get_running_loop().add_signal_handler(s, self.stop)
        failures, asking = 0, asyncio.create_task(self.ask_to_stop())  # noqa: F841 - a reference keeps the task alive
        while True:
            player = self.connect()
            await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(player.ps_client.listen(), player.ps_client.loop))
            for search in self.searches.values():
                search.abort()
            for task in list(self.client._active_tasks):  # answers of the closed connection
                self.loop.call_soon_threadsafe(task.cancel)
            code = getattr(getattr(self.client, "websocket", None), "close_code", None)
            say(f"connection closed, code {code}")
            if code == 4001:
                say("another process logged in as this bot")
                return FINAL
            if self.refusal and "Too many login attempts" not in self.refusal:
                return FINAL
            if self.finished:
                return 0
            failures = 0 if self.client.logged_in.is_set() else failures + 1
            if failures >= 3 and (self.check or (self.stopping and not self.games)):  # the arena is unreachable and no battle is known
                return 1 if self.check else 0
            await asyncio.sleep(65 if self.refusal else 1 if self.games else min(1 + 4 * failures, 30))  # at once after a drop: the clock may be running


def settings(net: Path, arms: dict | None, deep: dict | None, share: float) -> dict:
    """name -> (network file, settings of DeepSearcher or null for the one-turn search)"""
    if arms:
        return {arm: (str((d or {}).get("net", net)), None if d is None else {k: v for k, v in d.items() if k != "net"}) for arm, d in arms.items()}
    return {**({"one": (str(net), None)} if not deep or share < 1 else {}), **({"deep": (str(net), deep)} if deep else {})}


def searches_of(arms: dict, seed: int) -> dict[str, Search]:
    return {arm: Search(load(Path(net), (deep or {}).get("device", "cpu")), seed, deep) for arm, (net, deep) in arms.items()}


def server(token: str) -> str:
    """The arena, always; the address of a test server only for the test token."""
    if token.startswith("pka_fake"):
        return os.environ["ARENA_WS"]
    return "wss://pkmn.bot/showdown/websocket"


def credentials() -> tuple[str, str]:
    path = Path(os.environ["ARENA_ENV"]).resolve()
    if path.stat().st_mode & 0o077 or Path(__file__).resolve().parents[2] in path.parents:
        raise SystemExit(f"{path} must be private (mode 600) and outside the repository")
    env = dict(line.strip().split("=", 1) for line in path.read_text().splitlines() if "=" in line)
    return env["ARENA_BOT_NAME"], env["ARENA_BOT_TOKEN"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("net", type=Path)
    ap.add_argument("--check", action="store_true", help="log in, ask for no battles at once, and leave when none is being played")
    ap.add_argument("--results", type=Path, default=Path("arena-results.jsonl"))
    ap.add_argument("--deep", type=json.loads, help='settings of DeepSearcher, for example {"weights": [0, 0, 0, 1], "worlds": 64}')
    ap.add_argument("--share", type=float, default=1.0, help="with --deep: this share of the battles, the one-turn search plays the others")
    ap.add_argument("--arms", type=json.loads, help='with --trial: name -> settings of DeepSearcher, or null for the one-turn search; equal shares; the key net in an arm\'s settings: its own network file')
    ap.add_argument("--trial", help="name of the trial: decides with the battle's number which arm plays it")
    ap.add_argument("--lanes", type=int, default=0, help="search workers (lanes.py), at least as many as battles at a time; 0: one search an arm inside this process")
    a = ap.parse_args()
    if bool(a.arms) != bool(a.trial) or (a.arms and (a.deep or a.share != 1 or len(a.arms) < 2)):
        ap.error("--trial and --arms (two or more) belong together, without --deep and --share")
    name, token = credentials()
    seed, arms = int.from_bytes(os.urandom(3), "big"), settings(a.net, a.arms, a.deep, a.share)  # all loaded before the first connection
    close = lambda: None  # noqa: E731
    if a.lanes:
        lanes, raw = Lanes(a.lanes, arms, seed, say), {arm: load(Path(net), "cpu") for arm, (net, _) in arms.items()}
        searches = {arm: Arm(lanes, arm, net, bool(getattr(net, "own_tera_visible", False))) for arm, net in raw.items()}
        close = lanes.close
        say(f"{a.lanes} search workers")
    else:
        searches = searches_of(arms, seed)
    for arm, (net, _) in arms.items():
        say(f"arm {arm}: network {hashlib.sha256(Path(net).read_bytes()).hexdigest()[:16]}, sees its own Tera types: {bool(getattr(searches[arm].net, 'own_tera_visible', False))}")
    say("network and search ready")
    code = asyncio.run(Session(searches, a.share, a.trial, name, token, a.results, a.check, close).run())
    close()
    return code


if __name__ == "__main__":
    code = main()
    try:
        WRITER.submit(lambda: None).result(timeout=10)  # the last results
    except TimeoutError:
        say("the results file is not answering")
    sys.stdout.flush()
    os._exit(code)  # poke-env's loop thread and the Node host would keep the process alive
