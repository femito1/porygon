"""Which search-trained critic plays the match: the one with the lower select loss among those that change at least a given share of
searched decisions: python vf2_choose.py DIR SHARDS SHARE"""
import gzip
import json
import sys
from pathlib import Path

d, shards, least = Path(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
out = {"critics": {}, "recipe": None}
fit = json.loads((d / "fit-S.json").read_text())
for recipe in ("head", "full"):
    files = sorted((d / "probe-ok").glob(f"probe-{recipe}*.jsonl.gz"))
    assert len(files) >= .9 * shards, f"{recipe}: {len(files)} probe shards of {shards}"
    games = [r for f in files for r in map(json.loads, gzip.open(f, "rt")) if r["kind"] == "game"]
    searched, flips = sum(g["searched"] for g in games), sum(g["probe_flips"] for g in games)
    out["critics"][recipe] = {"shards": len(files), "games": len(games), "searched": searched, "flips": flips, "share": flips / searched, "select": fit[recipe]["select"]}
able = [r for r, c in out["critics"].items() if c["share"] >= least]
if able:
    out["recipe"] = min(able, key=lambda r: out["critics"][r]["select"])
print(json.dumps(out, indent=1))
