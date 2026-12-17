"""python fp_audit.py RUN REFERENCE_RUN : is a Foul Play run fit to be scored? (audits/R58-free.md: the iteration check alone also accepts empty logs)
Asks for: no iteration mismatch, as many logged iteration counts per Foul Play decision as in the reference run (within 5%), no crashed decision of ours, all clients reported, every game played."""
import ast
import re
import sys
from pathlib import Path


def facts(run):
    run = Path(run)
    ok = (run / "ITERS_OK").read_text()
    n = {k: int(v) for k, v in re.findall(r"(1000 single-option|N/2|N|decisions) (\d+)", ok)}
    logs = sorted(run.glob("vs-*.log"))
    stats = [ast.literal_eval(m[-1]) for f in logs if (m := re.findall(r"honest search: (\{.*\})", f.read_text()))]
    total = {k: sum(s[k] for s in stats) for k in ("decisions", "searched", "changed", "fallbacks", "crashes", "cut_short")}
    return {"mismatch": (run / "ITERS_MISMATCH").exists(), "foe_decisions": n["decisions"], "counts_per_decision": (sum(n.values()) - n["decisions"]) / n["decisions"],
            "games": sum(1 for _ in open(run / "battles.jsonl")), "clients": len(logs), "reported": len(stats), **total}


a, b = facts(sys.argv[1]), facts(sys.argv[2])
for k in a:
    print(f"{k:20s} {a[k]!s:>22.22} {b[k]!s:>22.22}")
bad = [w for w, x in {"iteration mismatch": a["mismatch"], "iteration counts missing": abs(a["counts_per_decision"] / b["counts_per_decision"] - 1) > .05, "crashed decisions": a["crashes"] > 0,
                      "a client did not report": a["reported"] < a["clients"], "games missing": a["games"] < b["games"]}.items() if x]
print("FIT TO BE SCORED" if not bad else f"NOT FIT: {', '.join(bad)}")
sys.exit(bool(bad))
