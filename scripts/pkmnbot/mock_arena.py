"""A local stand-in for pkmn.bot, to test arena.py: logins, unasked battles with the arena's framing, refused choices, dropped connections.

    python mock_arena.py PORT BATTLES DROP_EVERY    # the login server is on PORT + 1; every DROP_EVERY-th request closes the connection first

Checks every answer: room, request id, time. Prints one JSON line per battle and a summary, then exits."""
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

PORT, BATTLES, DROP = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
REFUSE = int(os.environ.get("MOCK_REFUSE", 0))  # every REFUSE-th answer is refused twice
NAME, TOKEN = os.environ["ARENA_BOT_NAME"], os.environ["ARENA_BOT_TOKEN"]
S = {"logins": 0, "bad_logins": 0, "battles": 0, "answers": 0, "wrong_rqid": 0, "no_rqid": 0, "invalid": 0, "timeouts": 0, "drops": 0, "injected": 0, "wins": 0}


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


class Arena:
    def __init__(self):
        self.ws, self.inbox, self.online, self.cancelled = None, asyncio.Queue(), asyncio.Event(), False
        self.done = asyncio.Event()

    async def connection(self, ws):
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
                self.ws = ws
                await ws.send(f"|updateuser| {NAME}|1|1|{{}}")
                await ws.send('|updatesearch|{"searching":[],"games":null}')
                self.online.set()
            elif text == "/cancelsearch":
                self.cancelled = True
                await ws.send("|popup|The arena starts nothing new for this bot")
                await ws.send(f'|updatesearch|{json.dumps({"searching": [], "games": self.games})}')
            elif text.startswith("/choose"):
                await self.inbox.put((room, text))
        if self.ws is ws:
            self.ws = None
            self.online.clear()

    games = None

    async def send(self, text):
        await self.online.wait()
        try:
            await self.ws.send(text)
        except (websockets.ConnectionClosed, AttributeError):
            pass

    async def battle(self, n):
        tag, rq = f"battle-gen9randombattle-{n}", 0
        S["battles"] += 1
        self.games = {tag: "x"}
        seed = [random.randrange(65536) for _ in range(4)]
        node = await asyncio.create_subprocess_exec(os.environ.get("PORYGON_NODE", "node"), str(Path(__file__).with_name("mock_battle.js")), json.dumps(seed),
                                                    stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, limit=1 << 24)

        def named(t):
            return "\n".join(x.replace("|player|p1|p1|", f"|player|p1|{NAME}|").replace("|player|p2|p2|", "|player|p2|Other Bot|")
                             if x.startswith("|player|") else {"|win|p1": f"|win|{NAME}", "|win|p2": "|win|Other Bot"}.get(x, x) for x in t.split("\n"))
        log, opened, slowest, crashes = [], False, 0.0, 0
        while True:
            e = json.loads(await node.stdout.readline())
            if e["t"] == "log":
                log.append(named(e["text"]))
                if opened:
                    await self.send(f">{tag}\n{log[-1]}")
                else:  # the arena's first message: the whole opening
                    opened = True
                    await self.send(f">{tag}\n|init|battle\n|title|x\n{log[-1]}")
            elif e["t"] == "error":
                S["invalid"] += 1
                print(json.dumps({"battle": tag, "error": e["text"]}), flush=True)
                await self.send(f">{tag}\n{e['text']}")
                slowest = max(slowest, await self.answer(node, tag, rq, req))
            elif e["t"] == "request":
                rq += 1
                req = {"rqid": rq, **e["req"]}
                if req.get("wait"):
                    await self.send(f">{tag}\n|request|{json.dumps(req)}")
                    continue
                S["asked"] = S.get("asked", 0) + 1
                if DROP and S["asked"] % DROP == 0:
                    S["drops"] += 1
                    ws, self.ws = self.ws, None
                    self.online.clear()
                    if random.random() < .5:  # in the middle of a decision
                        await ws.send(f">{tag}\n|request|{json.dumps(req)}")
                        await asyncio.sleep(.3)
                    await ws.close(1012)
                    await self.online.wait()
                    while not self.inbox.empty():
                        self.inbox.get_nowait()
                    await self.send(f">{tag}\n|init|battle\n|title|x\n" + "\n".join(log))
                elif S["asked"] % 17 == 0:
                    S["injected"] += 1
                    await self.send(f">{tag}\n|error|[Invalid choice] There is nothing for you to choose right now")
                    await self.send(f">{tag}\n|error|[Invalid choice] Sorry, too late to make a different move")
                await self.send(f">{tag}\n|request|{json.dumps(req)}")
                slowest = max(slowest, await self.answer(node, tag, rq, req))
            else:
                break
        S["wins"] += e["winner"] == "p1"
        self.games = None
        await self.send('|updatesearch|{"searching":[],"games":null}')
        print(json.dumps({"battle": tag, "winner": e["winner"], "requests": rq, "slowest_s": round(slowest, 2)}), flush=True)

    async def answer(self, node, tag, rq, req):
        t0, refused = time.monotonic(), 0
        while True:
            try:
                room, text = await asyncio.wait_for(self.inbox.get(), 45)
            except asyncio.TimeoutError:
                S["timeouts"] += 1
                text, room = f"/choose default|{rq}", tag
            choice, _, got = text.removeprefix("/choose ").partition("|")
            if room != tag or (got and int(got) != rq):
                S["wrong_rqid"] += 1
                continue
            S["no_rqid"] += not got
            if REFUSE and S["answers"] % REFUSE == REFUSE - 1 and refused < 2:
                refused += 1
                S["refused"] = S.get("refused", 0) + 1
                await self.send(f">{tag}\n|error|[Invalid choice] Can't move: test")
                continue
            S["answers"] += 1
            S["raw_default"] = S.get("raw_default", 0) + (choice == "default")
            node.stdin.write((choice + "\n").encode())
            await node.stdin.drain()
            return time.monotonic() - t0

    async def run(self):
        for n in range(BATTLES):
            await self.online.wait()
            await asyncio.sleep(1)
            if self.cancelled:
                await asyncio.sleep(8)
                break
            await self.battle(n)
        print(json.dumps(S), flush=True)


async def main():
    threading.Thread(target=http.server.ThreadingHTTPServer(("127.0.0.1", PORT + 1), Login).serve_forever, daemon=True).start()
    arena = Arena()
    async with websockets.serve(arena.connection, "127.0.0.1", PORT):
        await arena.run()
        await asyncio.sleep(1)

asyncio.run(main())
