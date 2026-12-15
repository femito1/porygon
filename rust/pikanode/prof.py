"""Where deep.py's time goes: prof.py and then deep.py's arguments."""
import sys
import time
from collections import Counter

import torch
from scripts.netv2_ledger import deep, ledger

T, N = Counter(), Counter()
call, ev = ledger.Host.call, deep.evaluate


def timed_call(self, op, **k):
    t = time.time()
    r = call(self, op, **k)
    T[op] += time.time() - t
    N[op] += len(k.get("batch", [0]))
    return r


def timed_ev(net, host, obs, device, temp):
    t = time.time()
    r = ev(net, host, obs, device, temp)
    T["evaluate"] += time.time() - t
    N["evaluate"] += len(obs)
    N["evaluate calls"] += 1
    return r


ledger.Host.call, deep.evaluate = timed_call, timed_ev
t = time.time()
deep.main()
print(f"total {time.time() - t:.1f} s on {torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu'}")
for k, v in T.most_common():
    print(f"{k:10s} {v:7.1f} s {N[k]:8d} items {1e6 * v / max(1, N[k]):8.0f} us each")
print(N["evaluate calls"], "evaluate calls")
