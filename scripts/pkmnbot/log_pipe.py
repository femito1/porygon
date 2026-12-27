"""log_pipe.py FILE : appends its input to FILE, on a disk that may be full, slow or not answer at all. The bot must never wait for it: one thread reads at once into memory, another writes; refused
lines are kept in order and tried again; beyond KEEP lines the oldest go, and their number is written instead. Ends with its input, not with a signal: the bot's last words come after TERM."""
import collections
import os
import signal
import sys
import threading
import time

KEEP, WAIT, LAST = 20000, float(os.environ.get("LOG_WAIT", 5)), 20  # lines in memory; seconds until a refused write is tried again; seconds for the rest after the end of the input


def main(path: str) -> None:
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, signal.SIG_IGN)
    lines, lost, pen, news, done = collections.deque(), 0, threading.Lock(), threading.Event(), threading.Event()

    def append(data: bytes) -> None:
        """All of it or nothing."""
        f = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            size = os.fstat(f).st_size
            try:
                if os.write(f, data) != len(data):
                    raise OSError("written in part")
                os.fsync(f)  # a shared disk may refuse only here
            except OSError:
                os.ftruncate(f, size)
                raise
        finally:
            os.close(f)

    def write() -> None:
        nonlocal lost
        while True:
            last = done.is_set()  # looked at before the lines: nothing comes after it
            with pen:
                n, gone, data = len(lines), lost, b"".join(lines)
            if n:
                try:
                    append((f"[{gone} lines lost: the disk did not take them]\n".encode() if gone else b"") + data)
                except OSError:
                    time.sleep(WAIT)
                    continue
                with pen:
                    since = lost - gone  # the oldest lines, pushed out while they were being written
                    for _ in range(n - since):
                        lines.popleft()
                    lost = max(since - n, 0)
            elif last:
                return
            else:
                news.wait(1)
                news.clear()
    writer = threading.Thread(target=write, daemon=True)
    writer.start()
    for line in sys.stdin.buffer:
        with pen:
            lines.append(line)
            if len(lines) > KEEP:
                lines.popleft()
                lost += 1
        news.set()
    done.set()
    news.set()
    writer.join(LAST)
    os._exit(0)


if __name__ == "__main__":
    main(sys.argv[1])
