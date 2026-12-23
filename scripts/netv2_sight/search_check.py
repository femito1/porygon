"""search_check.py plain|forced OUT NET FOE OTHER PAIRS WORLDS SEED : checks of SEARCH-PREREG.md, no result printed. Plays the search's own program (deep.main) and records
- a hash of every probability and value that a network gives (`plain` and `forced` must agree for blind networks: `forced` puts them behind the interface of a sighted one);
- for sighted rows: our own Tera types inside the simulated games are those of the real battle, in order; an opponent's type is shown only once it is used;
- how often the old approximate view (v21_view) differs from the exact columns."""
import base64
import hashlib
import json
import sys
from collections import Counter

import numpy as np
from porygon.v2.spec import MON_NUM, v21_view
from scripts.netv2_ledger import deep

mode, out, net, foe, other, pairs, worlds, seed = sys.argv[1:]
T, digest, n, real = MON_NUM.index("terastallized"), hashlib.sha256(), Counter(), {}
inner = deep.evaluate


def evaluate(net, host, observations, device, temp):
    r = inner(net, host, observations, device, temp)
    for legal, p, v in r:
        digest.update(np.asarray(legal, np.int64).tobytes() + np.round(p, 6).tobytes() + np.float64(round(v, 6)).tobytes())
    n["evaluations"] += len(r)
    return r


class Host(deep.PackedHost):
    def __init__(self, proc, own_tera, fast=False):
        super().__init__(proc, own_tera or mode == "forced", fast)

    def call(self, op, **args):
        reply = super().call(op, **args)
        if op == "hello" or not self.own_tera or not isinstance(reply, list):
            return reply
        for s in reply:
            seats = [(d["side"], d["obs"]) for d in s.get("decisions", ())] if isinstance(s, dict) else []
            if op == "world" and isinstance(s, dict) and s.get("obs"):
                seats = [(None, s["obs"])]
            for side, o in seats:
                x = np.frombuffer(base64.b64decode(o), dtype=self.row)[0]
                own, used = x["tera"][:6].tolist(), x["mon_num"][:, T] != 0
                n["rows"] += 1
                n["own type missing"] += sum(v == 0 for v in own)
                n["opponent type shown before use"] += int(((x["tera"][6:] != 0) & ~used[6:]).sum())
                view = v21_view({k: x[k] for k in ("mon_num", "tera", "tera_p")})
                n["rows where the old view errs"] += int((view["tera"] != x["tera_v21"]).any() or (view["tera_p"] != x["tera_p_v21"]).any())
                n["blind view shows an unused own type"] += int(((x["tera_v21"][:6] != 0) & ~used[:6]).sum())
                if side is None:
                    continue
                if "@" not in s["id"]:
                    real.setdefault((s["id"], side), own)
                    n["real rows"] += 1
                    n["real rows in another order"] += own != real[s["id"], side]
                    continue
                root = s["id"].rsplit("@", 1)[0]
                game = root.split("~")[0]
                focal = int(game.split(":")[1]) ^ root.endswith("~foe")
                if side == focal:
                    n["our rows in simulated games"] += 1
                    n["of which with wrong types"] += sorted(own) != sorted(real[game, side])
                    n["of which in another order"] += own != real[game, side]
        return reply


deep.evaluate, deep.PackedHost = evaluate, Host
sys.argv = ["deep", "--net", net, "--seed", seed, "--pairs", pairs, "--worlds", worlds, "--depth", "8", "--mean", "--fast", "--foe-depth", "4", "--foe-net", foe, "--first", "1.0", "--later", "1.0", "--other", other,
            "--device", "cuda", "--out", out]
deep.main()
rows = [json.loads(x) for x in open(out)]
games = hashlib.sha256(json.dumps([{k: v for k, v in r.items() if k != "seconds"} for r in rows if r["kind"] == "game"], sort_keys=True).encode()).hexdigest()
print(mode, "networks", digest.hexdigest()[:16], "games", games[:16], "errors", rows[-1].get("errors"), dict(n))
