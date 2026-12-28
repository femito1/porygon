"""A local stand-in for pkmn.bot, to test arena.py: logins, unasked battles with the arena's framing, refused choices, dropped connections.

    python mock_arena.py PORT BATTLES DROP_EVERY    # the login server is on PORT + 1; every DROP_EVERY-th request closes the connection first

MOCK_PARALLEL battles run at a time, and a dropped connection hits all of them. Checks every answer: room, request id, time. Prints one JSON line per battle, the times by arm and a summary, then exits."""
import asyncio
import http.server
import json
import os
import random
import sys
import threading
import time
import urllib.parse
from pathlib import Path

import websockets

sys.path.insert(0, str(Path(__file__).parents[2]))
from scripts.pkmnbot.arms import pick  # noqa: E402

PORT, BATTLES, DROP = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
REFUSE = int(os.environ.get("MOCK_REFUSE", 0))  # every REFUSE-th answer is refused twice
PARALLEL = int(os.environ.get("MOCK_PARALLEL", 1))  # battles at a time
CODES = [int(c) for c in os.environ.get("MOCK_CODES", "1012").split(",")]  # with which a dropped connection is closed, in turn
FOE_S = float(os.environ.get("MOCK_FOE_S", 0))  # mean seconds that the other side takes for a turn
TRIAL, _, ARMS = os.environ.get("MOCK_TRIAL", "").partition(":")  # "trial-3:live,sight": times are told for each arm
ONLY = os.environ.get("MOCK_ONLY")  # with MOCK_TRIAL: only battles of this arm
ANSWERS = int(os.environ.get("MOCK_ANSWERS", 0))  # with MOCK_TRIAL: more battles after the last one until every arm has given so many answers
SEED = os.environ.get("MOCK_SEED")  # the same teams, dice and other side in every run; and as many battles of each arm, in turn
TIMES: dict = {}  # arm -> seconds of every answer
NAME, TOKEN = os.environ["ARENA_BOT_NAME"], os.environ["ARENA_BOT_TOKEN"]
S = {"logins": 0, "bad_logins": 0, "battles": 0, "answers": 0, "wrong_rqid": 0, "no_rqid": 0, "invalid": 0, "timeouts": 0, "drops": 0, "injected": 0, "wins": 0}


def arm_of(tag):
    return pick(TRIAL, ARMS.split(","), tag) if TRIAL else "all"


def numbers_of(arm):  # a function of its own: written as a generator inside a dict comprehension, every arm got the last arm's battles
    return (n for n in range(10 ** 9) if arm_of(f"battle-gen9randombattle-{n}") == arm)


class Login(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        q = urllib.parse.parse_qs(self.rfile.read(int(self.headers["content-length"])).decode())
        ok = q["name"] == [NAME] and q["pass"] == [TOKEN]
        body = ("]" + json.dumps({"actionsuccess": ok, "assertion": "good" if ok else ";;wrong"})).encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


class Room:
    def __init__(self, n):
        self.tag, self.log, self.sent, self.open = f"battle-gen9randombattle-{n}", [], 0, False
        self.request, self.asked, self.inbox = None, False, asyncio.Queue()  # the request that waits for an answer, and whether this connection has been told


class Arena:
    def __init__(self):
        self.ws, self.online, self.cancelled = None, asyncio.Event(), False
        self.rooms, self.pen, self.dropping = {}, asyncio.Lock(), asyncio.Lock()

    def games(self):
        return json.dumps({"searching": [], "games": {t: "x" for t in self.rooms} or None})

    async def connection(self, ws):
        try:
            await self.talk(ws)
        except websockets.ConnectionClosed:
            pass
        if self.ws is ws:
            self.ws = None
            self.online.clear()

    async def talk(self, ws):
        await ws.send("|updateuser| Guest 1a|0|1|{}")
        await ws.send("|challstr|4|abc")
        async for m in ws:
            room, _, text = m.partition("|")
            if text.startswith("/trn "):
                name, _, assertion = text[5:].split(",", 2)
                if name != NAME or assertion not in ("good", TOKEN):
                    S["bad_logins"] += 1
                    await ws.send(f"|nametaken|{name}|Unknown bot name or invalid token.")
                    continue
                S["logins"] += 1
                async with self.pen:
                    await ws.send(f"|updateuser| {NAME}|1|1|{{}}")
                    await ws.send(f"|updatesearch|{self.games()}")
                    self.ws = ws
                    for r in list(self.rooms.values()):  # every open battle from its start, then what it waits for
                        r.sent, r.open, r.asked = 0, False, False
                        await self.tell(r)
                self.online.set()
            elif text == "/cancelsearch":
                self.cancelled = True
                await ws.send("|popup|The arena starts nothing new for this bot")
                await ws.send(f"|updatesearch|{self.games()}")
            elif text.startswith("/choose"):
                if room in self.rooms:
                    await self.rooms[room].inbox.put(text)
                else:
                    S["after_end"] = S.get("after_end", 0) + 1

    async def tell(self, r):
        """What the connection has not heard of this room yet. With the pen in hand."""
        new = r.log[r.sent:]
        if self.ws is None:
            return
        try:
            if new and not r.open:  # the arena's first message: the whole opening
                await self.ws.send(f">{r.tag}\n|init|battle\n|title|x\n" + "\n".join(new))
            else:
                for x in new:
                    await self.ws.send(f">{r.tag}\n{x}")
            r.sent, r.open = len(r.log), r.open or bool(new)
            if r.request is not None and not r.asked:
                await self.ws.send(f">{r.tag}\n|request|{json.dumps(r.request)}")
                r.asked = True
        except websockets.ConnectionClosed:
            pass

    async def flush(self, r):
        async with self.pen:
            await self.tell(r)

    async def send(self, text):
        async with self.pen:
            if self.ws is not None:
                try:
                    await self.ws.send(text)
                except websockets.ConnectionClosed:
                    pass

    async def drop(self):
        """The connection closes under every battle; the rooms go on when the bot has logged in again."""
        async with self.dropping:
            S["drops"] += 1
            async with self.pen:
                ws, self.ws = self.ws, None
                self.online.clear()
            if ws is not None:
                code = CODES[S["drops"] % len(CODES)]
                if code == 1006:  # no goodbye at all
                    ws.transport.abort()
                else:
                    await ws.close(code)
            await self.online.wait()

    async def battle(self, n):
        r = Room(n)
        tag, rq, arm = r.tag, 0, arm_of(r.tag)
        S["battles"] += 1
        self.rooms[tag] = r
        S["most_at_once"] = max(S.get("most_at_once", 0), len(self.rooms))
        dice = random.Random(f"{SEED} {n}") if SEED else random
        seed = [dice.randrange(65536) for _ in range(4)]
        node = await asyncio.create_subprocess_exec(os.environ.get("PORYGON_NODE", "node"), str(Path(__file__).with_name("mock_battle.js")), json.dumps(seed),
                                                    stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, limit=1 << 24)

        def named(t):
            return "\n".join(x.replace("|player|p1|p1|", f"|player|p1|{NAME}|").replace("|player|p2|p2|", "|player|p2|Other Bot|")
                             if x.startswith("|player|") else {"|win|p1": f"|win|{NAME}", "|win|p2": "|win|Other Bot"}.get(x, x) for x in t.split("\n"))
        times = TIMES.setdefault(arm, [])
        first = len(times)
        while True:
            e = json.loads(await node.stdout.readline())
            if e["t"] == "log":
                r.log.append(named(e["text"]))
                await self.flush(r)
            elif e["t"] == "error":
                known = "[Unavailable choice]" not in e["text"]  # else: trapped, or a move disabled, which nobody could know; the simulator sends a new request next
                S["invalid" if known else "unavailable"] = S.get("invalid" if known else "unavailable", 0) + 1
                print(json.dumps({"battle": tag, "error": e["text"]}), flush=True)
                await self.send(f">{tag}\n{e['text']}")
                if not known:
                    continue
                times.append(await self.answer(node, r, rq))
            elif e["t"] == "request":
                rq += 1
                req = {"rqid": rq, **e["req"]}
                if req.get("wait"):
                    await self.send(f">{tag}\n|request|{json.dumps(req)}")
                    continue
                if FOE_S:
                    await asyncio.sleep(random.expovariate(1 / FOE_S))
                S["asked"] = S.get("asked", 0) + 1
                k = S["asked"]
                if k % 17 == 0:
                    S["injected"] += 1
                    await self.send(f">{tag}\n|error|[Invalid choice] There is nothing for you to choose right now")
                    await self.send(f">{tag}\n|error|[Invalid choice] Sorry, too late to make a different move")
                r.request, r.asked = req, False
                await self.flush(r)
                if DROP and k % DROP == 0:
                    if random.random() < .5:  # in the middle of a decision
                        await asyncio.sleep(.3)
                    asyncio.create_task(self.drop())
                times.append(await self.answer(node, r, rq))
            else:
                break
        S["wins"] += e["winner"] == "p1"
        await self.flush(r)  # the result
        del self.rooms[tag]
        await self.send(f"|updatesearch|{self.games()}")
        print(json.dumps({"battle": tag, "arm": arm, "winner": e["winner"], "requests": rq, "slowest_s": round(max(times[first:], default=0), 2) if PARALLEL == 1 else None}), flush=True)

    async def answer(self, node, r, rq):
        t0, refused = time.monotonic(), 0
        while True:
            try:
                text = await asyncio.wait_for(r.inbox.get(), max(.01, 45 - (time.monotonic() - t0)))
            except asyncio.TimeoutError:
                S["timeouts"] += 1
                text = f"/choose default|{rq}"
            choice, _, got = text.removeprefix("/choose ").partition("|")
            if got and int(got) != rq:
                S["wrong_rqid"] += 1
                continue
            S["no_rqid"] += not got
            if REFUSE and S["answers"] % REFUSE == REFUSE - 1 and refused < 2:
                refused += 1
                S["refused"] = S.get("refused", 0) + 1
                await self.send(f">{r.tag}\n|error|[Invalid choice] Can't move: test")
                continue
            S["answers"] += 1
            S["raw_default"] = S.get("raw_default", 0) + (choice == "default")
            r.request = None
            node.stdin.write((choice + "\n").encode())
            await node.stdin.drain()
            return time.monotonic() - t0

    async def run(self):
        numbers = (n for n in range(10 ** 9) if not ONLY or arm_of(f"battle-gen9randombattle-{n}") == ONLY)
        arms = [ONLY] if ONLY else ARMS.split(",") if TRIAL else ["all"]
        mine = {a: numbers_of(a) for a in arms}
        turn = 0

        def following():
            nonlocal turn
            turn += 1
            return next(mine[arms[turn % len(arms)]]) if SEED else next(numbers)
        left, start = BATTLES, time.monotonic()

        async def slot():
            nonlocal left
            while left > 0 and not self.cancelled:
                left -= 1
                await self.online.wait()
                await asyncio.sleep(1)
                await self.battle(following())
            while ANSWERS and not self.cancelled and (few := [a for a in arms if len(TIMES.get(a, ())) < ANSWERS]):
                S["extra"] = S.get("extra", 0) + 1
                await self.online.wait()
                await self.battle(next(mine[few[0]]) if SEED else next(numbers))
        await asyncio.gather(*(slot() for _ in range(PARALLEL)))
        if self.cancelled:
            await asyncio.sleep(8)
        for arm, t in sorted(TIMES.items()):
            t = sorted(t)
            print(json.dumps({"arm": arm, "answers": len(t), **{f"p{q}": round(t[min(len(t) - 1, len(t) * q // 100)], 2) for q in (50, 95, 99)}, "max": round(t[-1], 2)}), flush=True)
        S["minutes"] = round((time.monotonic() - start) / 60, 1)
        print(json.dumps(S), flush=True)


async def main():
    threading.Thread(target=http.server.ThreadingHTTPServer(("127.0.0.1", PORT + 1), Login).serve_forever, daemon=True).start()
    arena = Arena()
    async with websockets.serve(arena.connection, "127.0.0.1", PORT):
        await arena.run()
        await asyncio.sleep(1)

asyncio.run(main())
