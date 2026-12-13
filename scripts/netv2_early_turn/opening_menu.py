"""Count how often the frozen Gen 9 policy can use a normal-move-only opening test."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess

from porygon.v2.model import load
from scripts.netv2_early_turn.pilot import HOST, Host, choose, chunks, rng, words


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    args = p.parse_args()
    seed, games = 8264873, 256
    net = load(args.checkpoint, "cpu")
    if net.gen != 9:
        raise ValueError("expected a Gen 9 checkpoint")
    counts = Counter()
    proc = subprocess.Popen([os.environ.get("PORYGON_NODE", "node"), str(HOST)], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, text=True)
    try:
        host = Host(proc, bool(getattr(net, "own_tera_visible", False)))
        for ids in chunks(list(range(games)), 32):
            batch = [{"id": i, "seed": words(seed, 0, i, 0),
                      "teamSeeds": [words(seed, 0, i, s) for s in (1, 2)]} for i in ids]
            states = host.call("new", batch=batch)
            if [state["id"] for state in states] != ids or any(state.get("error") for state in states):
                raise ValueError(f"wrong launch results in batch {ids[0]}")
            entries = [(state["id"], 0, decision["obs"])
                       for state in states for decision in state["decisions"] if decision["side"] == 0]
            if [i for i, _, _ in entries] != ids or any(state["turn"] != 1 for state in states):
                raise ValueError("expected a focal turn-one request in every battle")
            masks = {i: obs["action_mask"] for i, _, obs in entries}
            streams = {(i, 0): rng(seed, 1, i, 0) for i in ids}
            for i, order, _ in choose(net, host.fields, entries, streams, "cpu"):
                action = order["action"]
                family = "move" if 6 <= action < 10 else "switch" if action < 6 else "tera"
                counts[family] += 1
                if family == "move" and sum(masks[i][6:10]) > 1:
                    counts["move_with_alternative"] += 1
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    if proc.returncode:
        raise RuntimeError("simulator did not shut down cleanly")
    print(json.dumps({"seed": seed, "games": games, "counts": counts}, indent=2))


if __name__ == "__main__":
    main()
