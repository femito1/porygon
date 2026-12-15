"""Is this finished shard what its task asked for? python shard_ok.py DIR FILE.jsonl SEED PAIRS ARGS... (a vf2 task line); exit 1 and a reason if not."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def critic(d, name):
    return d / ("net.pt" if name == "orig" else f"critic-{name}.pt")


def main():
    d, path, seed, pairs, args = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5:]
    recs = [json.loads(x) for x in path.read_text().splitlines()]

    def sha(name):
        return hashlib.sha256(critic(d, name).read_bytes()).hexdigest()

    want = {"net": sha("orig"), "leaf": sha("orig"), "probe": None}
    for x in args:
        if x.startswith("LEAF="):
            want["leaf"] = sha(x[5:])
        if x.startswith("PROBE="):
            want["probe"] = sha(x[6:])
    c = recs[0]
    assert c["kind"] == "config" and int(c["seed"]) == seed and int(c["pairs"]) == pairs and c["universes"] == "16", "wrong seed, pairs or worlds"
    assert c["sha"] == want, "wrong networks"
    assert c["no_search"] == str("--no-search" in args) and c["true_worlds"] == c["imported"] == c["minrep"] == "False", "wrong mode"
    assert recs[-1]["kind"] == "end", "no end record"
    games = {r["id"]: r["score"] for r in recs if r["kind"] == "game"}
    assert len(games) == sum(r["kind"] == "game" for r in recs), "a game twice"
    assert set(games) <= {f"{p}:{s}" for p in range(pairs) for s in (0, 1)}, "a game that was not asked for"
    full = [p for p in range(pairs) if f"{p}:0" in games and f"{p}:1" in games]
    assert len(full) >= .95 * pairs, f"{len(full)} complete pairs"
    if "--no-search" not in args:
        assert sum(r["searched"] for r in recs if r["kind"] == "game") > 5 * len(games), "hardly any search"
    if "DUMP" in args:
        z = np.load(path.with_suffix(".npz"))
        rows = {}
        for p, s, v in zip(z["pair"], z["seat"], z["z"]):
            rows.setdefault(f"{p}:{s}", set()).add(float(v) if v == v else None)
        # every finished game is in the dump with its own score, and nothing else in the dump has a score
        assert set(games) <= set(rows) and all(v == {float(games[i])} if i in games else v == {None} for i, v in rows.items()), "dump and scores disagree"
        assert len({len(z[k]) for k in z.files}) == 1, "dump columns differ in length"


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001
        sys.exit(f"{sys.argv[2]}: {type(e).__name__} {e}")
