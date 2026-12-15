"""What Foul Play's own logs say about its battles: python fp_crashes.py fp0.log ... -> JSON.
finished: battles Foul Play followed to their end (it logs "Winner:"). crashes: each time its process ended, for whatever reason (the launcher
logs every exit; it never should exit during a match), with its state: "battle" and which one, "waiting"
(for a challenge), "starting" (no challenge awaited yet), or "unknown"."""
import json
import re
import sys

finished, crashes = [], []
for path in sys.argv[1:]:
    battle, state = None, "starting"
    for line in open(path, errors="replace"):
        m = re.search(r"Initialized (battle-\S+)", line)
        if m:
            battle, state = m[1], "battle"
        elif re.search(r"\bWinner: ", line):
            if battle:
                finished.append(battle)
            battle, state = None, "after a battle"
        elif "Waiting for a " in line and " challenge" in line:
            state = "waiting" if battle is None else "unknown"
        elif line.startswith("FOUL PLAY EXIT"):
            crashes.append({"log": path.rsplit("/", 1)[-1], "battle": battle, "state": state, "exit": int(line.split()[-1])})
            battle, state = None, "starting"
print(json.dumps({"finished": finished, "crashes": crashes}))
