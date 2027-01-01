"""Does another program search the same? python same_live.py NET ARMS.json ARM REQUESTS OUT [COUNT]: with the program on PYTHONPATH, every fifth recorded request (time_worlds.py) through DeepSearcher with the settings of ARM and no time limit;
OUT: what was played and the number of every searched move. Two programs that search alike write the same file on the same kind of card. python same_live.py same A B: says so, or exit code 1."""
import gzip
import json
import sys
from pathlib import Path


def main(net, arms, arm, requests, out, count=40):
    from porygon.v2.model import load
    from scripts.netv2_ledger.deepplayer import DeepSearcher
    data = json.load(gzip.open(requests))
    a = {k: v for k, v in json.loads(Path(arms).read_text())[arm].items() if k not in ("net", "seconds")}
    s, rows, found = DeepSearcher(load(Path(net), a["device"]).eval(), seed=5, seconds=1000.0, **a), [], []
    score = s.score
    s.score = lambda *x: found.append(score(*x)) or found[-1]
    for i, r in enumerate(data["requests"][::5][:int(count)]):
        found.clear()
        s.n = i
        rows.append([i, s.decide(r["stream"], r["focal"], data["username"]), [{str(k): v for k, v in (x or {}).items()} for x in found]])
    Path(out).write_text(json.dumps(rows))
    print(f"{len(rows)} requests, {sum(bool(x[2]) for x in rows)} searched")
    s.proc.kill()


def same(a, b):
    a, b = (json.loads(Path(x).read_text()) for x in (a, b))
    bad = [x[0] for x, y in zip(a, b, strict=True) if x != y]
    choices = sum(x[1] != y[1] for x, y in zip(a, b))
    print(f"{'SAME' if not bad else 'DIFFERENT'}: {len(a)} requests, {len(bad)} with other numbers, {choices} with another choice")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(same(*sys.argv[2:])) if sys.argv[1] == "same" else main(*sys.argv[1:])
