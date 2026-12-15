"""Task lists of VALUEFIT2: python vf2_tasks.py DIR"""
import sys
from pathlib import Path

d = Path(sys.argv[1])
for x in ("tasks", "claims", "done", "failed", "data", "match"):
    (d / x).mkdir(exist_ok=True)
data = [f"data{a}{k} {8267000 + k} 100 DUMP{' --no-search' if a == 'R' else ''}" for k in range(100) for a in "SR"]
match = [f"{a}{k} {8267200 + k} 80 LEAF={a}" for k in range(64) for a in ("orig", "S", "R")]
(d / "tasks/data.txt").write_text("\n".join(data) + "\n")
(d / "tasks/match.txt").write_text("\n".join(match) + "\n")
