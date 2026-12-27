"""scripts/pkmnbot/arena.py against a small arena: battles that were on before the first login, the order of the last messages when it is told to stop, and closing codes. And log_pipe.py."""
import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import websockets
from scripts.pkmnbot import arena

ROOT = Path(__file__).parents[1]


def play(monkeypatch, tmp_path, script, stop=False):
    """Run a Session against `script(ws, login number)`, which starts right after the login. (exit code, players, logins)"""
    players, logins = [], []

    async def both():
        async def serve(ws):
            await ws.send("|challstr|4|abc")
            async for m in ws:
                if "/trn " in m:
                    logins.append(m)
                    await ws.send("|updateuser| testbot|1|1|{}")
                    await script(ws, len(logins))
                elif "/cancelsearch" in m:
                    await script(ws, "cancel")
        async with websockets.serve(serve, "127.0.0.1", 0) as server:
            monkeypatch.setenv("ARENA_WS", f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}")
            s = arena.Session({"a": arena.SimpleNamespace(searcher=arena.SimpleNamespace(stats={}), abort=lambda owner=None: None, stats={})}, 1, None, "testbot", "pka_fake_test", tmp_path / "r.jsonl", False)
            connect = s.connect
            s.connect = lambda: players.append(connect()) or players[-1]
            if stop:
                s.stop()
            return await asyncio.wait_for(s.run(), 25)
    return asyncio.run(both()), players, logins


def games(*tags):
    return "|updatesearch|" + json.dumps({"searching": [], "games": {t: "x" for t in tags} or None})


def test_battles_from_before_the_first_login_and_closing_codes(monkeypatch, tmp_path):
    five = [f"battle-gen9randombattle-{k}" for k in range(5)]

    async def script(ws, n):
        await ws.send(games(*five[:n + 3]))  # the second time one more, begun while nobody was there
        await ws.send(games(*five[:n + 3], "battle-gen9randombattle-9"))  # begun now: it has all its time
        await asyncio.sleep(.3)
        await ws.close(4003 if n == 1 else 4001)
    code, players, logins = play(monkeypatch, tmp_path, script)
    assert code == arena.FINAL and len(logins) == 2  # 4003: again; 4001: another process plays
    assert players[0].hurry == set(five[:4]) and set(five) <= players[1].hurry


@pytest.mark.parametrize("list_first", [False, True])
def test_stop_when_the_last_messages_come_in_either_order(monkeypatch, tmp_path, list_first):
    async def script(ws, n):
        if n != "cancel":
            return await ws.send(games())
        for m in sorted((games(), "|popup|The arena starts nothing new for this bot"), key=lambda m: ("popup" in m) == list_first):
            await ws.send(m)
            await asyncio.sleep(.2)
    assert play(monkeypatch, tmp_path, script, stop=True)[0] == 0


def test_log_pipe_waits_for_nobody(tmp_path):
    out = tmp_path / "there" / "log"  # the folder is missing: every write is refused
    p = subprocess.Popen([sys.executable, ROOT / "scripts/pkmnbot/log_pipe.py", out], stdin=subprocess.PIPE, env={**os.environ, "LOG_WAIT": ".2"})
    start = time.monotonic()
    for k in range(21000):
        p.stdin.write(b"line %d of a log that nobody can write now\n" % k)
    p.stdin.flush()
    assert time.monotonic() - start < 5
    p.send_signal(signal.SIGTERM)
    time.sleep(.5)
    out.parent.mkdir()
    p.stdin.write(b"last words\n")
    p.stdin.close()
    assert p.wait(15) == 0
    lines = out.read_text().splitlines()
    assert lines[0].startswith("[1001 lines lost") and lines[1].startswith("line 1001 ") and lines[-2].startswith("line 20999 ") and lines[-1] == "last words" and len(lines) == 20001
