"""score.py DIR : pair scores of the side with the item fix (PREREG.md)."""
import json
import statistics as st
import sys
from pathlib import Path

pairs = []
for k in range(40):
    f = Path(sys.argv[1]) / "done" / f"{k}.jsonl"
    if not f.exists():
        continue
    r = [json.loads(x) for x in f.open()]
    assert r[0]["seed"] == str(8269000 + k) and r[0]["item_fix"] == "True" and r[0]["no_search"] == "True" and r[0]["pairs"] == "250" and r[-1]["kind"] == "end" and r[-1]["errors"] == 0, f
    g = {x["id"]: x["score"] for x in r if x["kind"] == "game"}
    assert len(g) == 500, f
    pairs += [(g[f"{p}:0"] + g[f"{p}:1"]) / 2 for p in range(250)]
m, h = st.mean(pairs), 1.96 * st.stdev(pairs) / len(pairs) ** .5
verdict = "NO VERDICT (98% of 10,000 pairs needed)" if len(pairs) < 9800 else "ADOPT" if m - h > .5 else "HARMFUL" if m + h < .5 else "candidate for training only"
print(f"{len(pairs)} pairs: {100 * m:.2f} [{100 * (m - h):.2f}, {100 * (m + h):.2f}] {verdict}")
