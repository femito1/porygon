"""How many simulated worlds may the big network have for the small one's thinking time? (PREREG.md, "Final, with the search")
time_worlds.py pick STREAMS FIRST BOT_NAME OUT.json.gz        200 requests of recorded arena games since battle FIRST, drawn once, before any timing
time_worlds.py time REQUESTS ARMS.json SMALL BIG OUT.json [counter]     the live bot's own search (DeepSearcher with the settings of the arena arm), one request at a time, both networks in turn on one card
counter: the second one searches with the extra option of scripts/netv2_counter (its network may be the same). '{"weights": [...]}' WORLDS instead: the second one has these settings and this fixed number of worlds,
and only this is answered: is it, by the middle pass of three, not slower than the first (netv2_main7085/SIXTURNS.md). Prints the number and the report; no game is played and no choice is looked at."""
import gzip
import json
import random
import signal
import statistics as st
import sys
import time
from pathlib import Path

from scripts.netv2_ledger.extplayer import SERVER_ONLY

N, BATTLES, PASSES, LIVE_S, HANG_S = 200, 400, 3, 19.0, 120  # HANG_S: a search that takes longer hangs; it is measured again, and more than 6 stop the timing


def requests(path, name):
    """[(messages so far, our seat)] for every request that was answered in this game; the messages as arena.py keeps them"""
    out, stream, focal = [], [], None
    for _, m in json.load(gzip.open(path)):
        if m.startswith("ANSWER"):
            if focal is not None:
                out.append((len(stream), focal))
            continue
        lines = [x for x in m.split("\n")[1:] if x.count("|") and x.split("|")[1] not in SERVER_ONLY]
        for x in lines:
            p = x.split("|")
            if len(p) > 3 and p[1] == "player" and p[3] == name:
                focal = int(p[2][1]) - 1
        if lines:
            stream.append("\n".join(lines))
    return stream, out


def pick(streams, first, name, out):
    rng = random.Random(9122900)
    files = sorted(f for f in Path(streams).glob("battle-*.json.gz") if int(f.name.split("-")[-1].split(".")[0]) >= int(first))
    every = []
    for f in sorted(rng.sample(files, BATTLES)):
        stream, asked = requests(f, name)
        every += [{"battle": f.name.split(".")[0], "stream": stream[:n], "focal": focal} for n, focal in asked]
    chosen = rng.sample(every, N)
    with gzip.open(out, "wt") as f:
        json.dump({"username": name, "requests": chosen}, f)
    print(f"{N} of {len(every)} requests of {BATTLES} of {len(files)} games")


def choose(compare, centre, full, most=4):
    """The largest even number of worlds that was not slower than small in EVERY group of three in which it was measured, once the next larger one has been measured too. compare(centre) ->
    {worlds: not slower than small} for centre - 2, centre and centre + 2. -> (worlds or None, what was seen)"""
    seen = {}
    for _ in range(most):
        for w, ok in compare(centre).items():
            seen.setdefault(w, []).append(bool(ok))
        fit = [w for w, oks in seen.items() if all(oks)]
        if fit and (max(fit) == full or max(fit) + 2 in seen):
            return max(fit), seen
        if not fit and min(seen) == 2:
            break
        centre = min(max(fit) + 2, full - 2) if fit else max(min(seen) - 4, 4)
    return None, seen


def measure(path, arms, small, big, out, option=None, fixed=None):
    import torch
    from porygon.v2.model import load
    from scripts.netv2_ledger.deepplayer import DeepSearcher
    data = json.load(gzip.open(path))
    todo, name = data["requests"], data["username"]
    deep = {k: v for k, v in json.loads(Path(arms).read_text())["sight"].items() if k not in ("net", "worlds", "chunk", "seconds")}
    full = json.loads(Path(arms).read_text())["sight"]["worlds"]
    s = {a: DeepSearcher(load(Path(f), deep.get("device", "cpu")).eval(), seed=5, worlds=full, chunk=full, seconds=1000.0, **{**deep, **((json.loads(option) if option.startswith("{") else {option: True}) if option and a == "big" else {})}) for a, f in (("small", small), ("big", big))}

    failed = []

    def hangs(*_):
        raise TimeoutError(f"no answer in {HANG_S} s")
    signal.signal(signal.SIGALRM, hangs)

    def one(arm, worlds, i):
        x = s[arm]
        x.worlds = x.chunk = worlds
        cold = False
        while True:  # a failed search is measured again: its time is no thinking time, whichever network it hits (counted in, two hangs of small gave big a third more time; found by Codex)
            x.n = i  # the same drawn teams in every pass
            searched, t = x.stats["searched"] + x.stats["fallbacks"], time.monotonic()
            try:
                signal.setitimer(signal.ITIMER_REAL, HANG_S, 5)  # again every 5 s: the search tidies up through the same host
                x.decide(todo[i]["stream"], todo[i]["focal"], name)
                signal.setitimer(signal.ITIMER_REAL, 0)
                if not cold:
                    return time.monotonic() - t, x.stats["searched"] + x.stats["fallbacks"] - searched
                cold = False  # the first answer of a new host is not timed either
            except Exception as e:  # noqa: BLE001 - the live bot starts a new host too
                signal.setitimer(signal.ITIMER_REAL, 0)
                failed.append(f"{arm} {worlds} request {i}: {e!r}"[:200])
                if len(failed) > 6:
                    sys.exit(f"{len(failed)} failed searches: {failed}")
                x.proc.kill()
                x.start()
                cold = True

    def run(plan, which, passes):
        """plan: [(arm, worlds)]; every request by all of them before the next one, in an order that turns. -> {(arm, worlds): [[(seconds, searched)] of each pass]}"""
        r = {p: [[] for _ in range(passes)] for p in plan}
        for k in range(passes):
            for j, i in enumerate(which):
                for z in range(len(plan)):
                    p = plan[(z + j + k) % len(plan)]
                    r[p][k].append(one(*p, i))
        return r

    def mean(x):  # the middle pass
        return st.median(st.mean(t for t, _ in one_pass) for one_pass in x)
    start = time.monotonic()
    run([("small", full), ("big", full)], range(0, N, 10), 1)  # warm
    if fixed:
        r = run([("small", full), ("big", int(fixed))], range(N), PASSES)
        done = {"fits": mean(r["big", int(fixed)]) <= mean(r["small", full]), "worlds": int(fixed), "option": json.loads(option), "card": torch.cuda.get_device_name() if torch.cuda.is_available() else "none",
                "failures": len(failed), "failed": failed[:20], "rows": [{"arm": a, "worlds": w, "mean_s": round(mean(x), 3), "passes_s": [round(st.mean(t for t, _ in q), 3) for q in x]} for (a, w), x in r.items()]}
        Path(out).write_text(json.dumps(done, indent=1))
        return print(json.dumps(done))
    first = run([("small", full), *(("big", w) for w in (8, 16, 32, full))], range(0, N, 5), 1)  # where to look; does not count
    goal, points = mean(first["small", full]), [(w, mean(first["big", w])) for w in (8, 16, 32, full)]
    centre = full
    for (w0, t0), (w1, t1) in zip(points, points[1:]):
        if t1 > goal:
            centre = w0 + (w1 - w0) * max(goal - t0, 0) / max(t1 - t0, 1e-9)
            break
    groups = []

    def compare(centre):  # what counts: three passes over all requests, small beside three numbers of worlds for big
        r = run([("small", full), *(("big", w) for w in (centre - 2, centre, centre + 2))], range(N), PASSES)
        groups.append(r)
        return {w: mean(r[a, w]) <= mean(r["small", full]) for a, w in r if a == "big"}
    worlds, tried = choose(compare, min(max(2 * round(centre / 2), 4), full - 2), full)
    if worlds is None:
        sys.exit(f"no number of worlds found: {tried}")
    r = next(g for g in reversed(groups) if ("big", worlds) in g)

    def report(p):  # of the last group with that number
        k = sorted(range(PASSES), key=lambda k: st.mean(t for t, _ in r[p][k]))[PASSES // 2]
        t = sorted(t for t, _ in r[p][k])
        return {"arm": p[0], "worlds": p[1], "mean_s": round(st.mean(t), 3), "passes_s": [round(st.mean(x for x, _ in q), 3) for q in r[p]], "p95_s": round(t[int(.95 * N)], 2), "longest_s": round(t[-1], 2),
                "searched": round(st.mean(n for _, n in r[p][k]), 3), "over_live_limit": sum(x > LIVE_S for x in t)}
    done = {"worlds": worlds, "card": torch.cuda.get_device_name() if torch.cuda.is_available() else "none", "minutes": round((time.monotonic() - start) / 60, 1), "failed": failed[:20], "failures": len(failed), "seen": tried, "rows": [report(p) for p in r], **({"option": option, "counterparts": s["big"].stats.get("counterparts", 0)} if option else {})}
    Path(out).write_text(json.dumps(done, indent=1))
    print(json.dumps(done))


if __name__ == "__main__":
    pick(*sys.argv[2:]) if sys.argv[1] == "pick" else measure(*sys.argv[2:])
