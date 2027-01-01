"""The two players of a check against Foul Play, and of the arena trial after it: each has its own network AND its own search. One table for run.sh, score.py, promote.sh and the tests.
(Until 2026-12-30 run.sh had one search for both and score.py asked for that one twice: SIXTURNS would have played the live bot against itself, and passed. Found by Codex astra.)
arms.py write CHECK DIR NEW_SHA16      DIR/live.json and DIR/new.json: what run.sh gives each player. Refuses a new network that does not belong to the check
arms.py trial CHECK BOT_DIR NEW_NET OUT.json   the same two players for scripts.pkmnbot.arena --arms; prints the names of the two arms"""
import json
import sys
from pathlib import Path

LIVE = "7969697382c42b9d"  # the live network, SIGHT
EIGHT = {"weights": [0.125] * 8, "worlds": 64, "chunk": 64, "seconds": 19, "device": "cuda", "first": 1.0, "later": 1.0, "other": "P4.pt", "min_prob": 0.01, "tau": 0.01}  # the live search (pkmnbot/best.json)
SIX = EIGHT | {"weights": [1 / 6] * 6, "worlds": 80, "chunk": 80}  # netv2_main7085/SIXTURNS.md, as it was timed and played
WORLDS = Path(__file__).with_name("DEDUCE_WORLDS")  # measured before the match's first game (netv2_deduce/match.sh), and copied beside this file from the match's program


def deduce():
    """netv2_deduce/MATCH-PREREG.md, as it was timed and played. Without the measured number of worlds there is no such player."""
    if not WORLDS.exists():
        sys.exit("DEDUCE: the number of worlds has not been measured")
    return EIGHT | {"deduce": True, "worlds": int(WORLDS.read_text()), "chunk": int(WORLDS.read_text())}


CHECKS = {"MAIN7085": ("main", EIGHT, False), "SIXTURNS": ("six", SIX, True), "DEDUCE": ("deduce", deduce, True)}  # the new arm's name on the arena, its search, and whether it has the live network


def players(check, folder):
    new = CHECKS[check][1]
    return {arm: search | {"other": f"{folder}/P4.pt"} for arm, search in (("live", EIGHT), ("new", new() if callable(new) else new))}


def wrong(check, folder, new_sha, live, new):
    """What is not as the table says. live, new: the searches that the two players were given."""
    want, same_net = players(check, folder), new_sha == LIVE
    out = [f"{arm}: not {check}'s search" for arm, got in (("live", live), ("new", new)) if got != want[arm]]
    if same_net != CHECKS[check][2]:
        out.append(f"new: {'the live' if same_net else 'another'} network, not {check}'s")
    if same_net and live == new:
        out.append("both players are the same one: nothing is compared")
    return out


if __name__ == "__main__":
    do, check, folder, x = sys.argv[1:5]
    p = players(check, folder)
    if do == "write":
        if bad := wrong(check, folder, x, p["live"], p["new"]):
            sys.exit(f"{check}: {', '.join(bad)}")
        for arm, search in p.items():
            Path(folder, f"{arm}.json").write_text(json.dumps(search) + "\n")
    elif do == "trial":
        name = CHECKS[check][0]
        Path(sys.argv[5]).write_text(json.dumps({"live": p["live"], name: p["new"] | ({} if CHECKS[check][2] else {"net": x})}) + "\n")
        print("live", name)
    else:
        sys.exit(__doc__)
