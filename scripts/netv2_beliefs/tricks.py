"""At which of the pilot's decisions had the opponent been handed an item by Trick or Switcheroo? Earlier orders are then explained with that item already held (audits/R54-weigh.md). Arguments as oracle.py; --out: one line per decision."""
import json
import re
import sys
from pathlib import Path

from scripts.netv2_beliefs import oracle
from scripts.netv2_ledger import deep


class Watching(deep.PackedHost):
    def call(self, op, **kw):
        if op == "oracle":
            streams = super().call("stream", batch=kw["batch"])
            for b, s in zip(kw["batch"], streams, strict=True):
                text = "\n".join(s["stream"])
                given = re.search(rf"^\|-item\|p{2 - b['focal']}[a-z]?: .*\[from\] move: (Trick|Switcheroo)", text, re.M)
                found.append({"id": b["id"], "turn": int(re.findall(r"^\|turn\|(\d+)", text, re.M)[-1]), "trick": bool(given)})
        return super().call(op, **kw)


found = []
deep.PackedHost = Watching
at = sys.argv.index("--out") + 1
target, sys.argv[at] = Path(sys.argv[at]), sys.argv[at] + ".oracle"
oracle.make(oracle.arguments())
target.write_text("".join(json.dumps(x) + "\n" for x in found))
