"""Is a Foul Play run fit to be scored?
    python fp_audit.py RUN REFERENCE_RUN GAMES      both arms of one job, GAMES registered for each
    python fp_audit.py --complete RUN GAMES         only: is every game there, in the server's record and in ours?
(Faults its earlier versions let through: audits/R58-free.md, R65-fpfree2.md, R66-fpfree2.md, R67-fpfree2.md, R68-replay.md, R69-replay.md.)
Every registered game must be in the server's record and in our client's exactly once, under the same room, players and result, won by one of its two players. The pairs are the first ones of the server's seed, all of
them, with the teams (every field of every set) swapped between the two games and the same as in the reference run, in the same order (the first Pokemon leads). Every client must report decisions, none of
them crashed. At most 1% of the games (one game, if that is more) ended off the board (clock, forfeit, our own time limit, both idle), for each side (a game both left idle counts for both): the clock is part of the
player, but not what we measure. At most 2% of our decisions, those that never started included, without a search because the host was killed or no time was left, and at most 2% without a reading of the clock. Foul Play's iteration
counts are checked line by line while it plays (fp_iters_check.py). Decisions cut short are the clock rule at work, which is part of the player: their share is printed, and is no fault."""
import ast
import json
import re
import sys
from pathlib import Path


CLIENTS = [f"vs-0-{c}.log" for c in range(4)]  # as in fp9_deep.sbatch


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def facts(run):
    run = Path(run)
    n = {k: int(v) for k, v in re.findall(r"(1000 single-option|N/2|N|decisions|restarts) (\d+)", (run / "ITERS_OK").read_text())}
    logs = sorted(run.glob("vs-*.log"))
    said = {f.name: ast.literal_eval(m[-1]) for f in logs if (m := re.findall(r"honest search: (\{.*\})", f.read_text()))}
    stats, first = list(said.values()), [f.name for f in logs if f.name.startswith("vs-0-")]  # later rounds only play games that are missing, or find nobody to play
    total = {k: sum(s.get(k, 0) for s in stats) for k in ("decisions", "searched", "changed", "fallbacks", "crashes", "killed", "skipped", "no_clock", "cut_short")}
    server, asked = rows(run / "battles.jsonl"), [r for f in sorted(run.glob("results-*.jsonl")) for r in rows(f)]
    ours = [r for r in asked if r["status"] != "no_accept"]  # a challenge nobody accepted made no battle, and another client played its game
    of = {b["roomid"]: b for b in server}
    won = lambda b, me: "tie" if not b["winner"] else "win" if b["winner"] == me else "loss"  # noqa: E731
    seats = lambda b: sorted((b["p1"], b["p2"]), key=lambda n: not n.startswith("hon"))  # noqa: E731 - our player first
    sound = lambda b: [n[:2] for n in seats(b)] == ["ho", "fp"] and (not b["winner"] or b["winner"] in seats(b))  # noqa: E731
    agree = sum((b := of.get(r["battle"])) is not None and sound(b) and seats(b) == [r["player"], r["opponent"]] and won(b, r["player"]) == r["outcome"] for r in ours)
    end = ["timeout" if r["status"] == "timeout" else r["end"].split("|")[-1] for r in ours]  # our own time limit may leave no message of the server's
    return {"mismatch": (run / "ITERS_MISMATCH").exists(), "foe_decisions": n["decisions"], "foe_restarts": n.get("restarts", 0),
            "games": len(server), "rooms": len(of), "results": len(ours), "result_rooms": len({r["battle"] for r in ours}), "agree": agree,
            "whole_pairs": sum(sorted(g) == [0, 1] for g in games_of_pairs(server).values()), 
            "ours_off_board": sum(e.startswith(("timeout", "hon", "All players")) for e in end), "theirs_off_board": sum(not e.startswith(("played", "timeout", "hon")) for e in end),
            "not_accepted": len(asked) - len(ours), "teams": teams(server), "scores": scores(server),
            "clients": first == CLIENTS, "unreported": len(logs) - len(stats), "idle_clients": sum(not said.get(c, {}).get("decisions") for c in first), **total}


def teams(server):
    """(pair, game) -> what our player had and what Foul Play had"""
    out = {}
    for b in server:
        both = [json.dumps(b[k], sort_keys=True) for k in ("p1team", "p2team")]
        out[b["pair"], b["game"]] = both if b["p1"].startswith("hon") else both[::-1]
    return out


def scores(server):
    """pair -> our score in it, a tie counts one half"""
    out = {}
    for b in server:
        out.setdefault(b["pair"], []).append(.5 if not b["winner"] else float(b["winner"].startswith("hon")))
    return {p: sum(g) / len(g) for p, g in out.items()}


def games_of_pairs(server):
    pairs = {}
    for b in server:
        pairs.setdefault(b["pair"], []).append(b["game"])
    return pairs


def incomplete(a, games):
    return [w for w, x in {
        "games missing": a["games"] != games or a["results"] != games, "a game recorded twice": a["rooms"] < a["games"] or a["result_rooms"] < a["results"],
        "records disagree": a["agree"] < a["results"], "broken pairs": 2 * a["whole_pairs"] != a["games"],
        "other pairs": set(a["teams"]) != {(p, g) for p in range(games // 2) for g in (0, 1)}}.items() if x]


def faults(a, b, games):
    few, off, t = .02 * (a["decisions"] + a["skipped"]), max(.01 * a["games"], 1), a["teams"]
    return incomplete(a, games) + [w for w, x in {
        "iteration mismatch": a["mismatch"], "Foul Play decided nothing": not a["foe_decisions"], "crashed decisions": a["crashes"] > 0,
        "clients missing": not a["clients"], "a client did not report": a["unreported"] > 0, "a client decided nothing": a["idle_clients"] > 0 or not a["decisions"],
        "teams not swapped": any(t.get((p, 0)) != (t.get((p, 1)) or [])[::-1] for p, g in t if not g), "other teams than the reference": t != b["teams"],
        "our games ended off the board": a["ours_off_board"] > off, "Foul Play's games ended off the board": a["theirs_off_board"] > off,
        "decisions without a search": a["killed"] + a["skipped"] > few, "no reading of the clock": a["no_clock"] > few}.items() if x]


if __name__ == "__main__":
    if sys.argv[1] == "--complete":
        bad = incomplete(facts(sys.argv[2]), int(sys.argv[3]))
        print("COMPLETE" if not bad else f"INCOMPLETE: {', '.join(bad)}")
        sys.exit(bool(bad))
    a, b = facts(sys.argv[1]), facts(sys.argv[2])
    print(f"cut short: {a['cut_short'] / max(a['decisions'], 1):.2%} of our decisions, in the reference {b['cut_short'] / max(b['decisions'], 1):.2%}")
    for k in a.keys() - {"teams", "scores"}:
        print(f"{k:20s} {a[k]!s:>22.22} {b[k]!s:>22.22}")
    bad = faults(a, b, int(sys.argv[3]))
    print("FIT TO BE SCORED" if not bad else f"NOT FIT: {', '.join(bad)}")
    sys.exit(bool(bad))
