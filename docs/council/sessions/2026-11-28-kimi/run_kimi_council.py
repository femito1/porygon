#!/usr/bin/env python3
"""Adversarial 3-agent Kimi K3.1 Pro council runner via `opencode run -m nvidia/kimi-k3.1-pro`.

Runs three orthogonal Kimi K3.1 Pro agents (Members A, B, C) in parallel across 3 rounds:
  R1: Blind independent high-value proposals (distinct adversarial research lenses)
  R2: Brutal anonymous cross-examination of the other two members' R1 proposals
  R3: Honest rebuttal (KEEP / REVISE / WITHDRAW), optional adoption, and final ranking

All context (CONTEXT_PACKET.md + results.csv row appendix in R2/R3) is embedded in the prompt
so each agent finishes in 1 NVIDIA NIM turn (~4-6 min) instead of burning hours on tool loops.
"""
import argparse
import concurrent.futures
import csv
import datetime
import json
import os
import pathlib
import re
import subprocess
import sys
import threading
import time

REPO = pathlib.Path("/home/nand/Documents/personal-projects/ShowdownAgent")
SESSION_DIR = REPO / "docs/council/sessions/2026-11-28-kimi"
ROUNDS_DIR = SESSION_DIR / "rounds"
BUDGET_FILE = SESSION_DIR / "BUDGET.tsv"
CONTEXT_FILE = SESSION_DIR / "CONTEXT_PACKET.md"
RESULTS_CSV = REPO / "docs/thesis/data/results.csv"

MODEL = "nvidia/kimi-k3.1-pro"
MEMBERS = ["A", "B", "C"]
LOCK = threading.Lock()

PERSONAS = {
    "A": (
        "First-Principles RL, Optimization & Self-Play Dynamics Theorist",
        "Your mandate: diagnose WHY G9q plateaued at 2.7B steps (g9q-34: 49.8% vs cd@2030), WHY MissingNo.Zero "
        "hits 66.7% raw vs Foul Play with a 3M-param PPO net while our 5.8M net stalls at 60.8%, and WHY dg-06 "
        "found 100% global-norm gradient clipping (coef ~0.4) and policy-gradient minibatch coherence ~0.005 "
        "(50-170x below critical batch size). Focus ruthlessly on optimization, batch/lr/clip/loss geometry, "
        "value/advantage estimation, critic pooling (mons_t.mean(1)), plasticity loss, exploration, self-play "
        "non-stationarity, and league/opponent-mix mechanics. Propose the sharpest, highest-EV steps to break "
        "the raw-net ceiling toward world-#1 strength."
    ),
    "B": (
        "Imperfect-Information Game Theory, Search & Representation Architect",
        "Your mandate: diagnose WHY Jaxcalibur's test-time IS-pUCT adds +100-150 Elo while our lookahead2 adds "
        "only +0.8-1.3 pts vs Foul Play (and 0 in short games, la2-len1) and deepen 4x was FLAT (ns-25), AND "
        "WHY short tactical games (<25 turns) bleed 11+ pts vs Foul Play in BOTH gen9 (dg-08) and gen4 (v2g4-16). "
        "Focus on imperfect-information game theory, search architecture, leaf evaluation, tactical calculation, "
        "belief/history/recurrent state, mid-network matchup tokens, and representation/architecture bottlenecks "
        "that make a raw net AND search genuinely world-class."
    ),
    "C": (
        "Adversarial Systems, Hidden-Bottleneck & Paradigm-Shift Contrarian",
        "Your mandate: attack EVERY sacred cow and hidden assumption in Porygon's stack that A and B will take "
        "for granted. Look closely at model capacity/depth under RL (4 layers, ffn_mult=1 -- never tested wider/"
        "deeper under RL, only data-limited BC bn-01!), silent bugs/mismatches in encoder_v2.js/damage.py/train.py, "
        "simulator throughput vs sample efficiency, offline/online hybrid loops, data/set-distribution drift, "
        "and radical high-leverage redesigns. Favor clever, falsifiable, high-EV moves that unlock a step-change "
        "rather than incremental tinkering."
    ),
}


COMPACT_REF = """## Compact Reference (Hard Rules, Baselines, Closed Rows & Hardware)
- **Standings vs Foul Play @200k:** gen9 LA2(cd@2030) 61.60 [58.80, 64.40] (`ns-32`), raw cd@2030 60.8 [57.9, 63.7] (`g9q-32`); gen4 incumbent 59.50 (`fp4-12`) / 58.25 (`ns-36`), raw R1b-F-cd@640M 59.85 (`v2g4-16`), LA2-gen4 58.58 (`ns-37`, Δ+0.33 KEEP `ns-38`).
- **2026-11-27 PLATEAU (`g9q-34`):** cd@2700 vs cd@2030 = 49.8% ± 1.8% (1,200 pairs, FUTILITY both ways). Prior steps gained +2.0..2.5 (`g9q-21`, `g9q-29`, `g9q-31`).
- **Short-game gap (<25t vs ≥25t):** gen9 cd@2030 53.4% vs 64.6% (`dg-08`), gen4 raw 51.5% vs 62.8% (`v2g4-16`), gen4 search 57.1% vs 60.3% (`fp4-12`); LA2 short-game Δ −3.0±7.7 (`la2-len1`).
- **Model & Recipe:** v2 = 4L, d=256, 8H, ffn_mult=1, 5.8M params, 21 tokens (no history, no recurrent belief), value head = `cat([field_t, mons_t.mean(1)])` (`model.py:437-440`). PPO: rollout 40,960, 3 epochs, batch 4096 (micro 2048), lr 7e-5 const, clip 0.1, ent 0.01, zero_avoid 0.003, vf 0.5 BCE, aux 0.1, max_grad_norm 0.5, GAE λ 0.754, opp mix 49% self / 36% frozen (BC-P3 + frozen-best) / 10% snaps / 5% baseline. `dg-06`: value/policy trunk grad = 3–4%, clipping active 100% (coef ~0.4), policy-grad coherence ~0.005 (noise scale ~2–7e5).
- **Closed / Failed:** deepen 4x FLAT (`ns-25` 51.72), V3 GPU-MCTS failed throughput (`ns-12`), NNUE failed (`ns-16/17`), ExIt-LA2 hard (`ns-27/28`) & soft (`ns-33/34`) NO-GO, P1 own pre-Tera 30M PARK (`g9q-33` 50.65), P5 speed+unlocked filter KILL (`dg-09`), G9r lr-anneal (`g9q-04/05`), G9t λ=0.5 (`g9q-09/10`), G9qent (`g9q-22`), bf16 (`g9q-20`), EMA (`v2g9-18`), actor-stream overlap (`v2g9-21`), BC-P4 2x wide (`bn-01` BC-only), G9E 100M exploiter 50.47 (`ns-30`).
- **Competitors:** Jaxcalibur (8.5M net ~2400 Elo + 16 history + 24 mid-net matchup + recurrent belief + depth-4/20,480-rollout/32-world IS-pUCT +100-150 Elo → 2557 peak); MissingNo.Zero (3M PPO net, no human data, gen9 66.7% raw, gen4 61.6% raw / 67.5% search).
- **Hardware & Power:** A30=G9q (don't disrupt before GO), A40=G9-P4 keep-alive (FREE for forks after offline gate; ~1.56k sps ≈ 5.6M steps/h), T4=gen4 (388 sps), Data host A16 (in-process h2h 4,000 pairs ≈ ±1.1 h2h in ~30 min), Slot 24 CPU+T4 (1,000 raw FP games ~2h, 1,000 LA2 FP games ~6h; ±3 pts), VM (T4, ~88 GPU-h). h2h→FP transfer ≈ 0.5×.
- **Hard Rules:** General strength only (no FP rule modeling/GPL code); no Jaxcalibur training data; per-side encoder routing for obs changes; pre-register 1 change at a time; never release GPU allocations."""


def load_results_appendix(text: str) -> str:
    rows = {r["id"]: r for r in csv.DictReader(RESULTS_CSV.open(newline="", encoding="utf-8"))}
    ids = sorted({i for i in re.findall(r"\b([a-z][a-z0-9]{0,6}-[a-z0-9]{1,8}[a-z]?)\b", text) if i in rows})
    if not ids:
        return ""
    cut = lambda s, n: (s or "").replace("\n", " ").replace("|", "/")[:n]
    lines = [
        "| id | date | question | arm A | arm B | harness | games | estimate [95% CI] | verdict | outcome |",
        "|" + "---|" * 10,
    ]
    for i in ids:
        x = rows[i]
        lines.append(
            f"| {i} | {x['date']} | {cut(x['question'], 140)} | {cut(x['arm_a'], 55)} | {cut(x['arm_b'], 55)} | "
            f"{cut(x['harness'], 65)} | {x['games']} | {x['estimate_pct']} [{x['ci_low']}, {x['ci_high']}] | "
            f"{cut(x['verdict'], 200)} | {x['outcome']} |"
        )
    return (
        f"\n\n---\n## Appendix: Verified `docs/thesis/data/results.csv` Rows ({len(ids)} cited ids)\n"
        + "\n".join(lines)
        + "\n"
    )


def build_prompt(round_name: str, member: str) -> str:
    ctx = CONTEXT_FILE.read_text(encoding="utf-8")
    role_title, role_desc = PERSONAS[member]

    no_tools_banner = (
        "**TOKEN BUDGET RULE (CRITICAL):** Your internal reasoning and final answer share a hard 16,384-token limit. "
        "Keep internal thinking brief and structured (under ~3,000 reasoning tokens) so your entire markdown response "
        "finishes cleanly in ONE pass without truncation.\n"
        "**EXECUTION RULE (CRITICAL):** Do NOT invoke any tools (no shell, no file reads, no web search). "
        "All verified repository facts, code details, Session 1 verdicts, and `results.csv` rows you need "
        "are already embedded below. Answer directly in ONE complete, rigorous response. Do not modify any file.\n"
    )

    if round_name == "R1":
        return f"""# Porygon Adversarial Council — Round 1: Independent Proposals (Member {member})

{no_tools_banner}
You are **Member {member}** on a 3-member adversarial research council (Members A, B, C; you cannot see the others in Round 1).
**Your research lens:** {role_title}.
{role_desc}

**Objective:** Propose the highest-value, highest-cleverness concrete steps to make Porygon the **best Pokémon Showdown random-battle bot in the world** (gen9 primary, gen4 validation bed) — breaking past our current 2.7B-step plateau (`g9q-34`, ~60.8% raw / 61.6% lookahead2 vs Foul Play @200k) and closing the gap to world #1 (Jaxcalibur, ~75–78% vs Foul Play / 2557 Elo).

**Strict Rules:**
- Obey EVERY hard rule in the Dossier (general strength only, no Foul Play exploitation/GPL code, no Jaxcalibur training data, pre-registerable one-change-at-a-time or cleanly factored experiments, realistic Imperial Slurm / GPU Dojo compute).
- Do NOT re-propose closed/failed rows without naming the exact row id and explaining the concrete mechanistic difference that the earlier test did not cover.
- Cite exact row ids (e.g. `g9q-34`, `dg-06`, `ns-25`) for every factual claim about our results. Separate measured facts from inferences ("I infer...").
- No hand-wavy boilerplate. Every proposal must have a concrete mechanism grounded in our actual architecture/code, an honest quantitative effect range, realistic cost, and a **sharp, cheap kill test** (preferably an offline/CPU/short-fork gate BEFORE burning multi-day GPU runs) with explicit `n` and numerical GO/KILL rule.

**Output format — ONLY the following markdown, nothing else:**
- 4 to 5 proposals, ranked by expected value per unit of cost (`gain × P(pass) / cost`).
- IDs: `{member}1`, `{member}2`, ...
- Keep each proposal tight and concrete (~350–450 words; total response ≤ 2,600 words).

```markdown
## {member}<n>: <crisp title>
- lever: <search | network/architecture | training/optimization | inputs/belief | data/league | infra/throughput | other>
- generations: <gen9 | gen4 | both>
- mechanism: <exact technical change in Porygon's code/math, and WHY it raises general strength vs Foul Play AND strong nets/humans>
- evidence for: <our exact row ids + competitor/literature evidence>
- evidence against / prior attempts: <row ids it might overlap with, and why this differs mechanistically>
- predicted effect: <points vs Foul Play @200k (range), and why>
- cost: <GPU-hours + device, CPU-hours, engineering days, risk to G9q>
- kill test: <CHEAPEST falsifiable pre-registerable gate: Stage 0 offline/diagnostic if possible, then Stage 1 arms, harness, n pairs, exact GO/KILL threshold, cost>
- scale-up if GO: <exact next step and cost>
- failure modes / confounds: <how this could fail or mislead>
```

End with ONE line:
`MEMBER {member} TOP PICK: <id> — <one crisp sentence why>.`

---
{ctx}
"""

    if round_name == "R2":
        others = [m for m in MEMBERS if m != member]
        other_blocks = []
        for o in others:
            txt = (ROUNDS_DIR / "R1" / f"{o}.md").read_text(encoding="utf-8")
            other_blocks.append(f"## Round-1 Proposals of Member {o}\n\n{txt}")
        own_txt = (ROUNDS_DIR / "R1" / f"{member}.md").read_text(encoding="utf-8")
        combined = "\n\n".join(other_blocks) + "\n\n" + own_txt
        appendix = load_results_appendix(combined)
        return f"""# Porygon Adversarial Council — Round 2: Brutal Cross-Examination (Member {member})

{no_tools_banner}
You are **Member {member}** ({role_title}).
Below are the Round-1 proposals of the OTHER two council members. Your job is to **adversarially stress-test and try to break every single one of them** — do NOT be polite. A bad idea you kill here saves days of GPU time; a strong idea you sharpen becomes a breakthrough. Be brutally honest AND fair: acknowledge genuine breakthroughs and show the exact fix for flawed-but-promising ideas.

**Attack checklist for every proposal:**
1. **Duplicate / already refuted?** Check against the Dossier and the `results.csv` Appendix below. Cite exact row ids.
2. **Wrong or misread number / code claim?** Verify against the Dossier and Appendix.
3. **Mechanism flaw?** Does the math/algorithm actually work in Pokémon Showdown random battles + our exact `v2` architecture/PPO/fastenv/poke-engine stack? Does it solve the actual 2.7B plateau (`g9q-34`) or short-game deficit (`dg-08`)?
4. **Inflated effect or unrealistic cost?** Check against our measured transfer (~0.5× h2h→FP) and hardware.
5. **Weak / confounded / underpowered kill test?** Check statistical power (4,000 in-process pairs ≈ ±1.1 h2h; 1,000 Showdown pairs ≈ ±3 pts), per-side encoder routing, single-variable isolation, or missing cheap Stage 0 offline gate. Propose a sharper, cheaper kill test.
6. **Hard-rule violation or Foul Play overfitting?**

**Output format — ONLY the following markdown, nothing else (keep each critique sharp and tight, ≤ ~180 words per proposal, so all critiques + synthesis finish cleanly in one pass):**

```markdown
### critique of <id>: <title>
- verdict: <STRONG | PROMISING-IF-FIXED | WEAK | DUPLICATE | RULE-BREAK>
- fatal flaws: <none, or concrete list>
- fixable flaws and the fix: <concrete fixes>
- evidence check: <cited ids/code facts verified or contradicted>
- better kill test: <sharper, cheaper falsification test if theirs is weak>
- my estimate of the effect: <points vs Foul Play @200k, range>
- rank among critiqued proposals: <1 = best of the other two members' proposals>
```

Then end with:
```markdown
## synthesis from Member {member}
- best roadmap (any member, including your own R1): <top 3-4 steps in exact execution order, including parallel tracks across A40 / data host / benchmark slot / VM, and why>
- what everyone missed: <the biggest blind spot across all 3 members' Round-1 proposals>
```

---
{chr(10).join(other_blocks)}
---
For reference only (do NOT critique your own proposals here; you may include them in your synthesis):
{own_txt}
---
{COMPACT_REF}
{appendix}
"""

    if round_name == "R3":
        others = [m for m in MEMBERS if m != member]
        own_txt = (ROUNDS_DIR / "R1" / f"{member}.md").read_text(encoding="utf-8")
        other_r1 = "\n\n".join(
            f"## Round-1 Proposals of Member {o}\n\n" + (ROUNDS_DIR / "R1" / f"{o}.md").read_text(encoding="utf-8")
            for o in others
        )
        crit_blocks = []
        for o in others:
            r2_txt = (ROUNDS_DIR / "R2" / f"{o}.md").read_text(encoding="utf-8")
            parts = re.split(r"(?m)^(?=### critique of )", r2_txt)
            mine = [p.strip() for p in parts if re.match(rf"### critique of {member}\d", p)]
            synth = re.split(r"(?m)^(?=## synthesis from Member )", r2_txt)
            synth_part = synth[1].strip() if len(synth) > 1 else ""
            block = f"## Critiques from Member {o}\n\n" + (
                "\n\n".join(mine) if mine else f"(no per-id header match; full R2 follows)\n{r2_txt}"
            )
            if synth_part:
                block += f"\n\n{synth_part}"
            crit_blocks.append(block)
        combined = own_txt + "\n\n" + "\n\n".join(crit_blocks) + "\n\n" + other_r1
        appendix = load_results_appendix(combined)
        return f"""# Porygon Adversarial Council — Round 3: Rebuttal, Revision & Final Commitment (Member {member})

{no_tools_banner}
You are **Member {member}** ({role_title}).
Below are your Round-1 proposals, the brutal critiques from the other two members, and their Round-1 proposals.

For EACH of your Round-1 proposals, decide with ruthless scientific honesty:
- **KEEP** (the critiques are wrong — rebut point-by-point with evidence/math),
- **REVISE** (the core idea survives, and you concretely fix every valid flaw and tighten the kill test), or
- **WITHDRAW** (the critics killed it — defending a dead idea wastes days of GPU compute; withdraw cleanly).

You may also **ADOPT & IMPROVE ONE** proposal from another member if it beats yours (credit its id).
Finally, provide your **FINAL TOP 3 HIGH-VALUE ROADMAP** (across ALL surviving ideas from any member) to make Porygon #1 in the world.

**Output format — ONLY the following markdown, nothing else:**

```markdown
## {member}<n>: <title> — KEEP | REVISE | WITHDRAW
- response to critiques: <point by point, citing row ids / math / code>
- revised proposal: <if KEEP or REVISE: concise updated fields — lever, generations, mechanism, predicted effect (range vs FP @200k), cost, sharp kill test (Stage 0 + Stage 1 with n and exact GO/KILL rule), scale-up if GO. Omit entirely if WITHDRAW.>
```

Optionally:
```markdown
## adopted: <other member's id> (improved)
- why it beats alternatives: <...>
- improved design & kill test: <...>
```

End with:
```markdown
## Member {member} Final Top 3 World-#1 Roadmap
1. <id/title> — <expected gain, kill-test cost/timeline, why #1>
2. <id/title> — <expected gain, kill-test cost/timeline, why #2>
3. <id/title> — <expected gain, kill-test cost/timeline, why #3>
```
`MEMBER {member} FINAL TOP PICK: <id> — <one crisp sentence>.`

---
## Your Round-1 Proposals
{own_txt}
---
## Critiques of Your Proposals (+ Rival Syntheses)
{chr(10).join(crit_blocks)}
---
## Other Members' Round-1 Proposals (for optional adoption / final roadmap)
{other_r1}
---
{COMPACT_REF}
{appendix}
"""

    raise ValueError(f"Unknown round: {round_name}")


def parse_opencode_jsonl(raw_path: pathlib.Path) -> tuple[str, dict, str]:
    texts = []
    tokens = {"input": 0, "output": 0, "reasoning": 0, "cache_read": 0, "cache_write": 0}
    session_id = ""
    errors = []
    for line in raw_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        if ev.get("sessionID") and not session_id:
            session_id = ev["sessionID"]
        etype = ev.get("type")
        if etype == "text":
            t = (ev.get("part") or {}).get("text", "")
            if t:
                texts.append(t)
        elif etype == "step_finish":
            tk = (ev.get("part") or {}).get("tokens") or {}
            tokens["input"] += int(tk.get("input", 0) or 0)
            tokens["output"] += int(tk.get("output", 0) or 0)
            tokens["reasoning"] += int(tk.get("reasoning", 0) or 0)
            c = tk.get("cache") or {}
            tokens["cache_read"] += int(c.get("read", 0) or 0)
            tokens["cache_write"] += int(c.get("write", 0) or 0)
        elif etype == "error":
            errors.append(str(ev.get("error")))
    return ("\n\n".join(texts).strip(), tokens, session_id or ("; ".join(errors)))


def append_budget(row: list):
    with LOCK:
        need_hdr = not BUDGET_FILE.exists() or BUDGET_FILE.stat().st_size == 0
        with BUDGET_FILE.open("a", encoding="utf-8") as f:
            if need_hdr:
                f.write("utc\tround\tmember\tinput\toutput\treasoning\tcache_read\ttotal\tseconds\tstatus\tsession_id\n")
            f.write("\t".join(str(x) for x in row) + "\n")


def run_member(round_name: str, member: str, timeout_s: int, max_retries: int, force: bool) -> bool:
    rdir = ROUNDS_DIR / round_name
    rdir.mkdir(parents=True, exist_ok=True)
    out_md = rdir / f"{member}.md"
    raw_jsonl = rdir / f"{member}.raw.jsonl"
    raw_err = rdir / f"{member}.raw.err"
    prompt_file = rdir / f"{member}.prompt.md"

    if out_md.exists() and out_md.stat().st_size >= 600 and not force:
        print(f"[skip] {round_name}/{member} already exists ({out_md.stat().st_size} bytes)", flush=True)
        return True

    prompt = build_prompt(round_name, member)
    prompt_file.write_text(prompt, encoding="utf-8")

    for attempt in range(1, max_retries + 1):
        t0 = time.time()
        print(
            f"[start] {round_name}/{member} attempt {attempt}/{max_retries} "
            f"(prompt {len(prompt)} chars, model={MODEL})",
            flush=True,
        )
        cmd = [
            "opencode", "run",
            "-m", MODEL,
            "--agent", "explore",
            "--format", "json",
            "--archived",
            "--auto",
            "--title", f"KimiCouncil-{round_name}-{member}",
            prompt,
        ]
        rc = 0
        try:
            with raw_jsonl.open("w", encoding="utf-8") as fo, raw_err.open("w", encoding="utf-8") as fe:
                proc = subprocess.run(cmd, cwd=str(REPO), stdout=fo, stderr=fe, timeout=timeout_s)
                rc = proc.returncode
        except subprocess.TimeoutExpired:
            rc = 124

        elapsed = int(time.time() - t0)
        text, tk, sid = parse_opencode_jsonl(raw_jsonl)
        tot = tk["input"] + tk["output"] + tk["reasoning"] + tk["cache_read"] + tk["cache_write"]
        ok = (rc == 0 and len(text) >= 600)
        status = "ok" if ok else f"FAILED(rc={rc},len={len(text)},try={attempt})"
        append_budget([
            datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            round_name, member, tk["input"], tk["output"], tk["reasoning"],
            tk["cache_read"], tot, elapsed, status, sid,
        ])
        print(
            f"[done]  {round_name}/{member}: {status} | {len(text)} chars | "
            f"in={tk['input']} out={tk['output']} rsn={tk['reasoning']} | {elapsed}s",
            flush=True,
        )
        if ok:
            out_md.write_text(text + "\n", encoding="utf-8")
            return True
        if attempt < max_retries:
            time.sleep(15)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("round", choices=["R1", "R2", "R3", "ALL"])
    ap.add_argument("--members", nargs="*", default=MEMBERS)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    rounds = ["R1", "R2", "R3"] if args.round == "ALL" else [args.round]
    for r in rounds:
        print(f"=== Launching {r} for members {args.members} in parallel ===", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(args.members)) as ex:
            futs = {ex.submit(run_member, r, m, args.timeout, args.retries, args.force): m for m in args.members}
            all_ok = True
            for fut in concurrent.futures.as_completed(futs):
                m = futs[fut]
                try:
                    ok = fut.result()
                except Exception as e:
                    print(f"[error] {r}/{m}: {e}", flush=True)
                    ok = False
                if not ok:
                    all_ok = False
        if not all_ok:
            print(f"=== {r} FAILED for one or more members ===", flush=True)
            sys.exit(1)
        print(f"=== {r} COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
