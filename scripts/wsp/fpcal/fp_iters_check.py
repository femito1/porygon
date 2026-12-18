"""fpcal iteration check: every per-state MCTS iteration count Foul Play logs must be the fixed budget.

    python fp_iters_check.py [--final] N LOG [LOG ...]      exit 0 = all counts OK, 1 = a mismatch (printed), 2 = usage

Reads Foul Play's INFO logs (one instance per file, decisions in order). A decision is the block from
"Sampling K battles at X ms each" to "Choice: ...". Each "Iterations i: V" line in it must be
  - N in a decision of 1000 ms states, N/2 rounded up to 1000 in one of 500 ms states (12-18, Codex R69: either was accepted in both), or
  - exactly 1000 on a state whose side one has a single option, recognised by that state's "Policy i: <move>
    visited 100.0%" line (with >= 2 options every option gets visited, so 100.0% cannot occur at 1000 visits):
    poke-engine's binding replaces the iteration budget by 100 when side one has <= 1 option ("force a quick exit")
    and its loop runs iterations in batches of 1000, so such a state always reports 1000 visits, in time-based runs
    as well (job 1173380's fp0.log, time-based: 168 "Iterations i: 1000" lines = 84 states, each logged by the worker
    and again by the main process; every one of them is a single-option state).
Why this exists: the first fpcal job (1173956) voided both arms because its check rejected those forced states;
the fixed-iteration launcher itself had taken effect (its fp0.logs show only N, N/2 and these 1000s).
Every state must be logged exactly twice, by the worker and by the main process (12-18, Codex R68: missing lines went unseen).
An unfinished trailing decision (the instance is still searching) is not checked; one cut off by a restart is, except for the number of its lines, and so is the trailing one
with --final (the instances have been stopped; 12-18, Codex R70). Prints one summary line, with the number of restarts.
"""
import re
import sys
from collections import Counter

SAMPLING = re.compile(r"Sampling (\d+) battles at (\d+)ms each")
ITERS = re.compile(r"Iterations (\d+): (\d+)\s*$")
POLICY = re.compile(r"Policy (\d+): .* visited ([0-9.]+)% ")
CHOICE = re.compile(r"\bChoice: ")
FORCED = 1000


def check(n: int, paths: list[str], final: bool = False) -> tuple[list[str], Counter]:
    half = (n // 2 + 999) // 1000 * 1000
    bad: list[str] = []
    seen: Counter = Counter()
    for path in paths:
        try:
            lines = open(path, errors="replace").read().splitlines()
        except FileNotFoundError:
            continue
        states, want = 0, n  # how many the current decision samples, and how many iterations each gets
        block = None  # [(state index, iterations)] of the current decision; None outside a decision
        visited: dict[int, float] = {}  # state index -> % of root visits on side one's most visited option

        def judge(whole: bool) -> None:
            for i, v in block:
                if v == want:
                    seen["N" if v == n else "N/2"] += 1
                elif v == FORCED and (visited.get(i) == 100.0 or (not whole and i not in visited)):
                    seen["1000 single-option"] += 1
                else:
                    bad.append(f"{path}: Iterations {i}: {v}, not {want} (state visited {visited.get(i)}%)")
            if whole and sorted(i for i, _ in block) != sorted([*range(states)] * 2):
                bad.append(f"{path}: {len(block)} iteration lines for {states} states")
            seen["decisions" if whole else "cut off"] += 1

        for line in lines:
            if line == "restarting":  # written by the loop that starts the instance again
                seen["restarts"] += 1
                if block is not None:
                    judge(False)
                    block = None
            elif m := SAMPLING.search(line):
                if block is not None:  # the instance was restarted in the middle of a decision
                    judge(False)
                states, want, block, visited = int(m.group(1)), n if m.group(2) == "1000" else half if m.group(2) == "500" else -1, [], {}
            elif m := ITERS.search(line):
                if block is None:  # an iteration line outside a decision block: report it rather than skip it
                    bad.append(f"{path}: outside a decision: {line.strip()}")
                else:
                    block.append((int(m.group(1)), int(m.group(2))))
            elif block is None:
                continue
            elif m := POLICY.search(line):
                visited[int(m.group(1))] = float(m.group(2))
            elif CHOICE.search(line):
                judge(True)
                block = None
        if final and block is not None:
            judge(False)
    return bad, seen


def main() -> None:
    args = sys.argv[1:]
    if final := args[:1] == ["--final"]:
        args = args[1:]
    if len(args) < 2:
        raise SystemExit(2)
    n = int(args[0])
    bad, seen = check(n, args[1:], final)
    summary = ", ".join(f"{k} {v}" for k, v in sorted(seen.items()))
    if bad:
        print(f"expected {n} or {(n // 2 + 999) // 1000 * 1000} (or 1000 on a single-option state), saw: "
              + " | ".join(bad[:3]) + f" [{len(bad)} bad; {summary}]")
        sys.exit(1)
    print(f"all iteration counts OK ({summary})")


if __name__ == "__main__":
    main()
