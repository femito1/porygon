"""python fp_audit.py RUN REFERENCE_RUN : is a Foul Play run fit to be scored? (audits/R58-free.md: the iteration check alone also accepts empty logs;
audits/R65-fpfree2.md: the first version also accepted unreadable battle rows, missing clients and games lost on the clock, the second one duplicate rows, other rooms and idle clients;
audits/R66-fpfree2.md: the third one ties because both players were idle, and it stopped at a challenge that was never accepted;
audits/R67-fpfree2.md: the fourth one other pairs, teams that were never swapped and every game won on Foul Play's clock, and it refused a run for the clients of a make-up round)
Every game must be in the server's record and in our client's exactly once, under the same room, players and result, two to a pair; every client must report decisions, none of them
crashed. The pairs are the first ones of the server's seed, all of them, with the teams swapped between the two games and the same teams as in the reference run. Against the reference
run: as many games and first-round clients, as many logged iteration counts per Foul Play decision (within 5%). At most 1% of the games ended off the board (clock, forfeit, our own time
limit, both idle), for each side: the clock is part of the player, but not what we measure. At most 2% of our decisions killed or without a reading of the clock (each). Decisions cut short are the clock rule at work,
which is part of the player: their share is printed, for the report, and is no fault."""
import ast
import json
import re
import sys
from pathlib import Path


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def facts(run):
    run = Path(run)
    n = {k: int(v) for k, v in re.findall(r"(1000 single-option|N/2|N|decisions) (\d+)", (run / "ITERS_OK").read_text())}
    logs = sorted(run.glob("vs-*.log"))
    first = sum(f.name.startswith("vs-0-") for f in logs)  # later rounds only play games that are missing, or find nobody to play
    stats = [ast.literal_eval(m[-1]) for f in logs if (m := re.findall(r"honest search: (\{.*\})", f.read_text()))]
    total = {k: sum(s.get(k, 0) for s in stats) for k in ("decisions", "searched", "changed", "fallbacks", "crashes", "killed", "no_clock", "cut_short")}
    server, asked = rows(run / "battles.jsonl"), [r for f in sorted(run.glob("results-*.jsonl")) for r in rows(f)]
    ours = [r for r in asked if r["status"] != "no_accept"]  # a challenge nobody accepted made no battle, and another client played its game
    of = {b["roomid"]: b for b in server}
    won = lambda b, me: "tie" if not b["winner"] else "win" if b["winner"] == me else "loss"  # noqa: E731
    agree = sum((b := of.get(r["battle"])) is not None and {b["p1"], b["p2"]} == {r["player"], r["opponent"]} and won(b, r["player"]) == r["outcome"] for r in ours)
    return {"mismatch": (run / "ITERS_MISMATCH").exists(), "foe_decisions": n["decisions"], "counts_per_decision": (sum(n.values()) - n["decisions"]) / n["decisions"],
            "games": len(server), "rooms": len(of), "results": len(ours), "result_rooms": len({r["battle"] for r in ours}), "agree": agree,
            "whole_pairs": sum(sorted(g) == [0, 1] for g in games_of_pairs(server).values()), "off_board": sum(r["end"] != "played" for r in ours),
            "ours_off_board": sum(r["status"] == "timeout" or (r["end"] != "played" and r["end"].split("|")[-1].startswith(("hon", "All players"))) for r in ours),
            "not_accepted": len(asked) - len(ours), "teams": teams(server),
            "clients": first, "unreported": len(logs) - len(stats), "idle_clients": max(first - sum(s["decisions"] > 0 for s in stats), 0), **total}


def teams(server):
    """(pair, game) -> what our player had and what Foul Play had"""
    out = {}
    for b in server:
        both = [sorted((m["name"], m["level"], *sorted(m["moves"]), m["ability"], m["item"], m["teraType"]) for m in b[k]) for k in ("p1team", "p2team")]
        out[b["pair"], b["game"]] = both if b["p1"].startswith("hon") else both[::-1]
    return out


def games_of_pairs(server):
    pairs = {}
    for b in server:
        pairs.setdefault(b["pair"], []).append(b["game"])
    return pairs


def faults(a, b):
    few, t = .02 * a["decisions"], a["teams"]
    pairs = {(p, g) for p in range(a["games"] // 2) for g in (0, 1)}
    return [w for w, x in {
        "iteration mismatch": a["mismatch"], "iteration counts missing": abs(a["counts_per_decision"] / b["counts_per_decision"] - 1) > .05, "crashed decisions": a["crashes"] > 0,
        "clients missing": a["clients"] != b["clients"], "a client did not report": a["unreported"] > 0, "a client decided nothing": a["idle_clients"] > 0 or not a["decisions"],
        "games missing": a["games"] != b["games"] or a["results"] != b["results"], "a game recorded twice": a["rooms"] < a["games"] or a["result_rooms"] < a["results"],
        "records disagree": a["agree"] < a["results"], "broken pairs": 2 * a["whole_pairs"] != a["games"],
        "other pairs": set(t) != pairs, "teams not swapped": any(t.get((p, 0)) != (t.get((p, 1)) or [])[::-1] for p, g in t if not g), "other teams than the reference": t != b["teams"],
        "our games ended off the board": a["ours_off_board"] > .01 * a["games"], "Foul Play's games ended off the board": a["off_board"] - a["ours_off_board"] > .01 * a["games"], "hosts killed": a["killed"] > few,
        "no reading of the clock": a["no_clock"] > few}.items() if x]


if __name__ == "__main__":
    a, b = facts(sys.argv[1]), facts(sys.argv[2])
    print(f"cut short: {a['cut_short'] / max(a['decisions'], 1):.2%} of our decisions, in the reference {b['cut_short'] / max(b['decisions'], 1):.2%}")
    for k in a.keys() - {"teams"}:
        print(f"{k:20s} {a[k]!s:>22.22} {b[k]!s:>22.22}")
    bad = faults(a, b)
    print("FIT TO BE SCORED" if not bad else f"NOT FIT: {', '.join(bad)}")
    sys.exit(bool(bad))
