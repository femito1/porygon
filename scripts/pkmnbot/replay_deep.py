"""Replay recorded arena games (streams/*.json.gz) through DeepSearcher with the settings of arena.py --deep: seconds per decision, fallbacks, memory.
python -m scripts.pkmnbot.replay_deep NET STREAMS GAMES BOT_NAME DEEP_JSON"""
import gzip
import json
import resource
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from porygon.v2.model import load
from scripts.netv2_ledger.deepplayer import DeepSearcher
from scripts.netv2_ledger.extplayer import SERVER_ONLY

net, streams, games, name, deep = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4], json.loads(sys.argv[5])
s = DeepSearcher(load(net, deep.get("device", "cpu")).eval(), seed=5, **deep)
times, bad, same = [], Counter(), 0
for f in sorted(streams.glob("*.json.gz"))[-games:]:
    stream, focal = [], None
    for _, m in json.load(gzip.open(f)):
        if m.startswith("ANSWER"):
            if focal is not None:
                a = time.monotonic()
                try:
                    same += "ANSWER /choose " + s.decide(stream, focal, name) == m.split("|")[0]
                except Exception as e:  # noqa: BLE001
                    bad[repr(e)[:150]] += 1
                times.append(time.monotonic() - a)
            continue
        lines = [x for x in m.split("\n")[1:] if x.count("|") and x.split("|")[1] not in SERVER_ONLY]
        for x in lines:
            p = x.split("|")
            if len(p) > 3 and p[1] == "player" and p[3] == name:
                focal = int(p[2][1]) - 1
        if lines:
            stream.append("\n".join(lines))
t = np.array(times)
node = Path(f"/proc/{s.proc.pid}/status").read_text().split("VmRSS:")[1].split("kB")[0].strip()
print(f"{games} games, {len(t)} decisions; seconds: mean {t.mean():.2f}, median {np.median(t):.2f}, 95% {np.quantile(t, .95):.2f}, longest {t.max():.2f}; same choice as played {same / len(t):.2f}")
print(s.stats, "failures", dict(bad), "node MB", int(node) // 1024, "python MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)
print(dict(s.why.most_common(10)))
