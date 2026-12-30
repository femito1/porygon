"""Pool opponents without wasted work (owner: netv2): `--opp-fast load,slots,split` of the trainer.

Measured on the main training (3,022 updates, 2026-12-30, docs/council/astra-20261227/DECISION-3.md): the pool
opponents' networks took 7.8 s of every 25.4 s update, of which about 3.3 s went into ~47 loads of 72 ms, 1.5 s into
~1,340 slot fills of `OppStack` and the rest into the forwards. None of the three changes what an opponent plays.

- load  : `Loader.load(path)` instead of `model.load(path)`. Two thirds of a load were random initial weights that
          the file overwrites at once. The first file of a kind is loaded normally and kept as a template; the next ones
          are the template's module tree with their own parameters, moved to the device in one copy. Buffers (static
          tables, damage layer) are shared between the nets of a template, so a file whose buffers differ in one bit gets
          a template of its own. Anything unexpected takes `model.load`.
- slots : `OppStack.bind(nets, keep=True)`: a net keeps its slot while other nets act (stacked.py).
- split : `split(counts)`: the few nets with many rows apart from the many with one or two, when that saves enough
          padding (Astra's rule, 2026-12-30)."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import torch
from torch import nn

from porygon.v2 import model as M

PARTS = ("load", "slots", "split")


def parts(text: str) -> frozenset[str]:
    """The value of --opp-fast: a comma list of PARTS ('' = none, 'all' = all)."""
    got = frozenset(PARTS if text == "all" else (p for p in text.split(",") if p))
    assert got <= set(PARTS), f"--opp-fast: unknown part in {text!r}, known: {', '.join(PARTS)}"
    return got


def split(counts: list[int], *, rows: int = 100, share: float = 0.08, padding: float = 0.12, nets: int = 4) -> int:
    """How many of the nets with these row counts, most rows first, go into the first of two stacked forwards so that
    the padded rows are fewest; 0 = one forward (fewer than `nets` nets, or the split saves fewer than `rows` rows or
    `share` of them, or less than `padding` of the single forward is padding)."""
    c, k = sorted(counts, reverse=True), len(counts)
    if k < nets:
        return 0
    one = k * c[0]
    two, at = min((i * c[0] + (k - i) * c[i], i) for i in range(1, k))
    saved = one - two
    return at if saved >= rows and saved >= share * one and one - sum(c) >= padding * one else 0


def _tree(m: nn.Module, params: dict[str, nn.Parameter], prefix: str = "") -> nn.Module:
    """A module like m with the parameters of `params` (by full name) and m's own buffers and constants."""
    new = m.__class__.__new__(m.__class__)
    d = {k: v.copy() if type(v) in (dict, list) or isinstance(v, dict) else v for k, v in m.__dict__.items()
         if k not in ("_cache", "_cache_key", "_stack_signature", "_damage_compiled", "_damage_layer_untrimmed")}
    d["_parameters"] = {n: None if p is None else params[prefix + n] for n, p in m._parameters.items()}
    d["_buffers"] = dict(m._buffers)
    # a subtree without parameters (the damage layer) is shared as it is
    d["_modules"] = {n: c if c is None or next(c.parameters(), None) is None else _tree(c, params, f"{prefix}{n}.")
                     for n, c in m._modules.items()}
    new.__dict__ = d
    return new


class _Template:
    def __init__(self, ck: dict, device):
        self.net = M.net_from_checkpoint(ck, "cpu").eval()
        names = [n for n, _ in self.net.named_parameters(remove_duplicate=False)]
        assert len(names) == len(list(self.net.parameters())), "tied parameters"
        self.shapes = {n: p.shape for n, p in self.net.named_parameters()}
        self.buffers = {k: v.clone() for k, v in self.net.state_dict().items() if k not in self.shapes}
        self.keys = set(ck["state_dict"])
        assert self.keys == set(self.shapes) | set(self.buffers), "the file lacks or adds entries"
        self.net.to(device)
        self.sizes = [s.numel() for s in self.shapes.values()]

    def fits(self, sd: dict) -> bool:
        return (sd.keys() == self.keys and all(sd[n].shape == s for n, s in self.shapes.items())
                and all(sd[k].dtype == v.dtype and torch.equal(sd[k], v) for k, v in self.buffers.items()))


class Loader:
    """`load(path)` gives the net `model.load(path, device)` gives, faster from the second file of a kind on."""
    MAX = 8  # templates kept per kind (files of one kind with different buffers)

    def __init__(self, device):
        self.device, self.templates = torch.device(device), {}
        self.fast = self.slow = 0

    @torch.no_grad()
    def load(self, path) -> M.Net:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        sd, tera = ck["state_dict"], bool(ck.get("own_tera_visible"))
        kind = self.templates.setdefault((ck["gen"], tuple(sorted((k, repr(v)) for k, v in ck["cfg"].items())), tera), [])
        t = next((t for t in kind if t.fits(sd)), None)
        if t is None:
            self.slow += 1
            if len(kind) < self.MAX:
                try:
                    kind.append(_Template(ck, self.device))
                except AssertionError:  # an unusual file: the ordinary way, every time
                    pass
            return M.net_from_checkpoint(ck, self.device).eval()
        self.fast += 1
        flat = torch.cat([sd[n].reshape(-1) for n in t.shapes]).to(self.device).float()  # one copy to the device
        params = {n: nn.Parameter(x.view(s)) for (n, s), x in zip(t.shapes.items(), flat.split(t.sizes))}
        return _tree(t.net, params)


class Trial:
    """--opp-fast measured during ordinary training (Astra's fourth decision, 2026-12-30): four times 20 updates
    without, 40 with and 20 without it. It begins when the job's copy of the old opponents has ended (`log`, the job's
    train.log, has a line 'opponents: ...'; with a small pool too many opponents would be in the cache) and 20 updates are done.
    An update's seconds run from before the actor's refresh to the end of its learning: no evaluation, no checkpoint.
    PASSED: at least 10% more decisions a second overall and at least 5% in each of the four repetitions, no failed
    load, no stack given up, no number that is not finite. The verdict goes to `out`; until then, and without a pass,
    training goes on without --opp-fast."""
    BLOCK, WARM, OVERALL, EACH = 20, 20, 1.10, 1.05

    def __init__(self, on: str, out: Path, log: Path, device=None):
        self.on, self.out, self.log = on, Path(out), Path(log)
        self.cuda = device is not None and torch.device(device).type == "cuda"
        self.updates, self.rows, self.verdict = 0, [], None  # rows: one dict per measured update
        self.ready = False

    def now(self) -> str:
        """The parts in force in the coming update."""
        if self.verdict is not None:
            return self.on if self.verdict["verdict"] == "PASSED" else ""
        if not self.ready:
            self.ready = self.updates >= self.WARM and self._copied()
            if not self.ready:
                return ""
        if self.cuda and len(self.rows) % self.BLOCK == 0:
            torch.cuda.reset_peak_memory_stats()
        return self.on if len(self.rows) // self.BLOCK % 4 in (1, 2) else ""

    def _copied(self) -> bool:
        try:
            return " opponents: " in self.log.read_text(errors="replace")
        except OSError:
            return False

    def add(self, decisions: int, seconds: float, st: dict) -> dict | None:
        """One finished update; the verdict when this was the last one."""
        self.updates += 1
        if not self.ready or self.verdict is not None:
            return None
        get = lambda *keys: float(sum(st.get(k, 0.0) for k in keys))  # noqa: E731
        self.rows.append({
            "on": len(self.rows) // self.BLOCK % 4 in (1, 2), "decisions": int(decisions), "seconds": float(seconds),
            "loads": get("pool/load_attempts_snapshot", "pool/load_attempts_frozen"),
            "failed": get("pool/load_failures_snapshot", "pool/load_failures_frozen", "perf/col_opp_uniform"),
            "stack_errors": get("perf/col_opp_stack_errors"), "opponents_s": get("perf/col_opp_fwd_s"),
            "rows": get("perf/col_opp_rows"), "padded": get("perf/col_opp_rows_padded"),
            "finite": all(math.isfinite(v) for k, v in st.items() if k.startswith("loss/")),
            "allocated": torch.cuda.max_memory_allocated() / 2 ** 30 if self.cuda else 0.0,
            "reserved": torch.cuda.max_memory_reserved() / 2 ** 30 if self.cuda else 0.0})
        if len(self.rows) < 16 * self.BLOCK:
            return None
        self.verdict = self.judge(self.rows, self.BLOCK) | {"parts": self.on, "ended": time.strftime("%FT%TZ", time.gmtime())}
        tmp = self.out.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(self.verdict | {"updates": self.rows}))
            os.replace(tmp, self.out)
        except OSError as e:  # a full disk must not stop the training: the verdict holds here, the next start measures again
            self.verdict["not_written"] = repr(e)
        return self.verdict

    @classmethod
    def judge(cls, rows: list[dict], block: int) -> dict:
        def gain(part):
            speed = [sum(r["decisions"] for r in part if r["on"] is on) / sum(r["seconds"] for r in part if r["on"] is on)
                     for on in (False, True)]
            return speed[1] / speed[0], speed
        overall, speed = gain(rows)
        each = [gain(rows[i:i + 4 * block])[0] for i in range(0, len(rows), 4 * block)]
        why = []
        if not overall >= cls.OVERALL:
            why.append(f"overall {overall:.3f} < {cls.OVERALL}")
        if not all(x >= cls.EACH for x in each):
            why.append(f"a repetition below {cls.EACH}")
        for key, text in (("failed", "opponents not loaded"), ("stack_errors", "stacked forward given up")):
            if any(r[key] for r in rows):
                why.append(text)
        if not all(r["finite"] for r in rows):
            why.append("a loss that is not finite")
        arm = {}
        for name, on in (("without", False), ("with", True)):
            a = [r for r in rows if r["on"] is on]
            arm[name] = {k: round(sum(r[k] for r in a) / len(a), 3) for k in ("seconds", "loads", "opponents_s", "rows", "padded")}
            arm[name] |= {k: round(max(r[k] for r in a), 2) for k in ("allocated", "reserved")}
        return {"verdict": "FAILED" if why else "PASSED", "why": why, "overall": round(overall, 4), "each": [round(x, 4) for x in each],
                "decisions_per_s": [round(x, 1) for x in speed], "without": arm["without"], "with": arm["with"]}
