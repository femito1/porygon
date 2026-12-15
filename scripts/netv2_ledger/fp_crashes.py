"""Battles in which Foul Play crashed, from its instances' logs: python fp_crashes.py fp0.log ... -> JSON list."""
import json
import re
import sys

out = []
for path in sys.argv[1:]:
    battle = None  # the battle being played, None between battles
    for line in open(path, errors="replace"):
        m = re.search(r"Initialized (battle-\S+)", line)
        if m:
            battle = m[1]
        elif re.search(r"\bWinner: ", line):
            battle = None
        elif line.startswith("FOUL PLAY ENDED"):
            out.append({"log": path.rsplit("/", 1)[-1], "battle": battle})
            battle = None
print(json.dumps(out))
