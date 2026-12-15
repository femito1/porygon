"""What Foul Play's own logs say about its battles: python fp_crashes.py fp0.log ... -> JSON.
finished: battles Foul Play played to the end (it logs "Winner:"). crashes: each time it ended, with the battle it was in (null: between battles).
A battle on the server that is not in `finished` was not played out by Foul Play, whatever the reason."""
import json
import re
import sys

finished, crashes = [], []
for path in sys.argv[1:]:
    battle = None
    for line in open(path, errors="replace"):
        m = re.search(r"Initialized (battle-\S+)", line)
        if m:
            battle = m[1]
        elif re.search(r"\bWinner: ", line):
            if battle:
                finished.append(battle)
            battle = None
        elif line.startswith("FOUL PLAY ENDED"):
            crashes.append({"log": path.rsplit("/", 1)[-1], "battle": battle})
            battle = None
print(json.dumps({"finished": finished, "crashes": crashes}))
