"""view_check.py RESULTS.jsonl BATTLES : does a network that sees its own Tera types get the right ones in a real battle? No result is read. For the last BATTLES arena battles, at every decision
the bot took, the position is built from its message stream as online (op `ext`), once with and once without own Tera types: ours must be those of the server's request, everything else the same,
and the columns that a blind network gets next to a sighted one must be exactly the blind ones."""
import base64
import gzip
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from porygon.v2.spec import TYPE_ID
from scripts.netv2_ledger.deep import PackedHost
from scripts.netv2_ledger.extplayer import SERVER_ONLY

results = Path(sys.argv[1])
js = Path(sys.modules["scripts.netv2_ledger.deep"].__file__).with_name("host.js")
hosts = [PackedHost(subprocess.Popen([os.environ["PORYGON_NODE"], str(js)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True), sighted, True) for sighted in (True, False)]
n = Counter()
for line in results.read_text().splitlines()[-int(sys.argv[2]):]:
    tag, stream, order, req = json.loads(line)["battle"], [], None, None
    path = results.parent / "streams" / f"{tag}.json.gz"
    if not path.exists():
        continue
    n["battles"] += 1
    for _, message in json.load(gzip.open(path, "rt")):
        if not message.startswith("ANSWER "):
            lines = [x for x in message.split("\n")[1:] if x.startswith("|") and x.split("|")[1] not in SERVER_ONLY]
            if lines:
                stream.append("\n".join(lines))
            for x in lines:
                if x.startswith("|request|{"):
                    req = json.loads(x[9:])
                    order = order or [p["ident"] for p in req["side"]["pokemon"]]
            continue
        focal, types = int(req["side"]["id"] == "p2"), {p["ident"]: TYPE_ID[p["teraType"].lower()] for p in req["side"]["pokemon"]}
        got = []
        for h in hosts:
            r = h.call("ext", batch=[{"id": "x", "stream": stream, "focal": focal, "username": req["side"]["name"]}])[0]
            h.call("eforget", batch=[{"id": "x"}])
            got.append(np.frombuffer(base64.b64decode(r["obs"]), dtype=h.row)[0])
        a, b = got
        n["decisions"] += 1
        n["own types wrong"] += a["tera"][:6].tolist() != [types[k] for k in order]
        n["own chances wrong"] += any(a["tera_p"][i, types[k]] != 1 or a["tera_p"][i].sum() != 1 for i, k in enumerate(order))
        n["own types hidden from the blind"] += int((b["tera"][:6] == 0).sum())
        n["opponent differs"] += bool((a["tera"][6:] != b["tera"][6:]).any() or (a["tera_p"][6:] != b["tera_p"][6:]).any())
        n["blind columns differ"] += bool((a["tera_v21"] != b["tera"]).any() or (a["tera_p_v21"] != b["tera_p"]).any())
        n["other fields differ"] += any(not np.array_equal(a[k], b[k]) for k in b.dtype.names if k not in ("tera", "tera_p"))
print(dict(n))
bad = sum(n[k] for k in n if "wrong" in k or "differ" in k)
sys.exit("FAULTS" if bad or not n["decisions"] else 0)
