"""lanes_gate.py sum MOCK_LOG RESULTS BATTLES OUT.json : one run of test-lanes.sh, by arm.
lanes_gate.py gate ONE.json MANY.json AT_ONCE [ARM,ARM] : may the bot play that many battles at a time in a randomised trial? ONE: one battle at a time on the same card. Limits proposed by Codex before any timing
(2026-12-27): an answer within 8 s (95%), 15 s (99%) and always 30 s of the arena's 45; searches cut short at most 1% and at most 0.5 points more than one at a time; the two arms' difference
at most 0.5 points, 1 s (95%) and 2 s (99%) more than one at a time; no failure at all. At least 1,000 answers and 300 searches an arm.
Three at a time first, then five: five is used if it passes too and plays at least 20% more battles an hour than three (Codex, 2026-12-27)."""
import json
import sys
from pathlib import Path

BAD = ("timeouts", "wrong_rqid", "no_rqid", "invalid", "bad_logins", "after_end")


def summary(mock, results, battles):
    said = [json.loads(x) for x in Path(mock).read_text().splitlines() if x.startswith("{")]
    arms = {x["arm"]: {k: v for k, v in x.items() if k != "arm"} for x in said if "answers" in x and "arm" in x}
    totals = said[-1] if said and "minutes" in said[-1] else {}
    rows = [json.loads(x) for x in Path(results).read_text().splitlines()]
    for r in rows:  # growing totals: an arm's last battle has them all
        arms.setdefault(r["arm"], {}).update({k: r["search_totals"].get(k, 0) for k in ("decisions", "searched", "cut_short", "fallbacks", "crashes")})
    for a in arms.values():
        a["cut_%"] = 100 * a.get("cut_short", 0) / max(a.get("searched", 0) + a.get("fallbacks", 0), 1)
    return {"complete": bool(totals) and len({r["battle"] for r in rows}) == len(rows) == totals["battles"] >= battles, "at_once": totals.get("most_at_once"), "minutes": totals.get("minutes"), "battles_an_hour": round(60 * totals["battles"] / max(totals["minutes"], .1), 1) if totals else None,
            "drops": totals.get("drops"), "bad": {k: totals.get(k, 0) for k in BAD} if totals else {}, "arms": arms}


def gate(one, many, at_once, arms=("live", "sight")):
    out = [f"{name}: {r['at_once']} at once instead of {n}" for name, r, n in (("one at a time", one, 1), ("many", many, at_once)) if r["at_once"] != n]
    out += [f"arms {sorted(r['arms'])}" for r in (one, many) if sorted(r["arms"]) != sorted(arms)]
    for name, r in (("one at a time", one), ("many", many)):
        if not r["complete"] or not r["bad"] or any(v != 0 for v in r["bad"].values()) or r["drops"] or any(a.get("crashes") for a in r["arms"].values()):
            out.append(f"{name}: not a clean run")
        out += [f"{name}, {n}: too few ({a.get('answers')} answers, {a.get('searched')} searches)" for n, a in r["arms"].items() if a.get("answers", 0) < 1000 or a.get("searched", 0) < 300]
    if set(one["arms"]) != set(many["arms"]):
        return out
    for n, a in many["arms"].items():
        out += [f"{n}: {k} {a[k]:.2f} > {most:.2f}" for k, most in (("p95", 8), ("p99", 15), ("max", 30), ("cut_%", 1), ("cut_%", one["arms"][n]["cut_%"] + .5)) if a[k] > most]
    if len(many["arms"]) == 2:
        for k, most in (("cut_%", .5), ("p95", 1), ("p99", 2)):
            a, b = (abs(x[k] - y[k]) for x, y in (r["arms"].values() for r in (one, many)))
            if b - a > most:
                out.append(f"the arms differ by {b:.2f} in {k}, one at a time by {a:.2f}")
    return out


if __name__ == "__main__":
    if sys.argv[1] == "sum":
        s = summary(sys.argv[2], sys.argv[3], int(sys.argv[4]))
        Path(sys.argv[5]).write_text(json.dumps(s))
        print(json.dumps(s))
        sys.exit(not s["complete"])
    faults = gate(*(json.loads(Path(p).read_text()) for p in sys.argv[2:4]), int(sys.argv[4]), sys.argv[5].split(",") if len(sys.argv) > 5 else ("live", "sight"))
    print("PASS" if not faults else "FAIL: " + "; ".join(faults))
    sys.exit(bool(faults))
