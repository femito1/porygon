# LA2-gen4 follow-up: lookahead2 vs the incumbent gen4 bot, Foul Play at fixed 200k
**Status: BINDING.** Written 2026-11-26 before any game of this design. The decision rule is the one main signed on
2026-11-24, copied verbatim below. Cluster copy: `/vol/bitbucket/fr1226/porygon-ws-fastenv/council/la2-gen4-fp/PREREG.txt`
(r--), md5 in `PREREG.md5`. Deviations after arming go in `NOTES.txt`, never here.
`C` = `/vol/bitbucket/fr1226/porygon-ws-fastenv`, `W` = `/vol/bitbucket/fr1226/porygon-ws-wsp`,
`NV` = `/vol/bitbucket/fr1226/porygon-ws-netv2`, gloria = `/vol/bitbucket/fr1226/gloria` (read only).

## Why this run exists
LA2-gen4 stage 1 (PREREG md5 283faf5f, slot 1555552, VERDICT 2026-11-25 15:34Z) read **GO**: lookahead2(R1b-F-cd@640M,
δ* 0.0025, K 8, T 0.5) vs the same raw net, 52.28% [50.27%, 54.28%] over 1,000 duplicate pairs, lower 95% 50.268% > 50.0
(overrides 20.8% of 76,124 searched decisions, fallbacks 0). Main's signed next step, from that PREREG and from
ORCHESTRATOR.md: lookahead2 vs the incumbent gen4 bot on fresh identical Foul Play gen4 @200k pairs.

## The rule (main, 2026-11-24, verbatim)
Adopt LA2-gen4 as the gen4 bot iff the paired lower 95% > 0. Otherwise the gen4 bot stays the incumbent
(search + fitted eval + v1@500M prior).

## Arms (one thing changes: our player)
Both arms play Foul Play gen4 at a FIXED 200,000 iterations per state (poke-engine's `iterations` argument, the P3
launcher and its iteration check; no Foul Play code copied). Same duplicate-server seed, same side of each team pair.
- **Incumbent**, exactly the fp4-04 configuration P3 measured (fp4-12): gloria's search player, `--ms 1000 --samples 4
  --prior-weight 0.25`, eval `gloria/src/porygon/data/eval_r1.json` (md5 178ffcb1), prior
  `gloria/runs/20261025-195826-301040/final_model.zip` (sha256 e90aa0ae…68a3), K = 4 Foul Play instances, 24 CPUs,
  workers = 24 − 4 − 3 = 17. Launcher = the unmodified P3 script
  `W/council/p3-gen4/code/fp4_iters.sbatch` (md5 32433427) with `fp_fixed_iters.py` (md5 5b9ff869) and
  `fp_iters_check.py` (md5 a1ff4886). Its run directory stays under `W/council/p3-gen4/runs/` because that path is
  hardcoded; tags `g4s` (smoke) and `g4m` (main) do not match P3's `foulplay-i-` / `foulplay-ii-` globs.
- **Lookahead2**, the stage-1 player:
  `lookahead:C/nets/g4r1bf-cd-640.04M.pt,margin=0.0025,temperature=0.5,worlds=8,workers=11,leaf_device=cuda`
  (net md5 90bf853d). Foul Play is started the same way (the P3 fixed-iteration launcher, gen4 venv, 200,000 iterations
  per 1,000 ms state) through fastenv's slot harness, with CONC = 4 so both arms have four Foul Play instances.

## Identical pairs
- One server per arm, not ten blocks. Block j = 1 only, so the slot harness's seed string is `<tag>b1`.
- **Main seed string `4261126b1`** (tag 4261126). **Smoke seed string `4261126smokeb1`.** New: not in results.csv, the
  ledger, or another PREREG at the time this file was sealed.
- Both servers are the duplicate-battle server (fastenv's and netv2's `room-battle.js` must be byte-identical; the
  chain refuses to play otherwise). `PORYGON_DUPLICATE_GROUP='^fp'` on both, so Foul Play is team A in game 0 and the
  sides swap in game 1. The slot harness's default group is `^pa`; this run sets `NS_DUP_GROUP=^fp` and our usernames
  stay `pa…`, which does not match `^fp`. That is what makes the sides match the incumbent. It is not a change to the
  decision rule.
- A pair counts only when both games are logged in both arms and the two teams' species sets match (`la2_gen4_fp.py`).
  Smoke must be exactly 2 matching pairs and 0 mismatches, or the main games do not start. Main needs at least 900
  matching pairs, else line 1 is `VOID` and nothing is adopted.

## n
1,000 duplicate pairs (2,000 games) per arm, the same n as stage 1. P3's paired difference at 500 pairs had a
half-width of 3.92 points (v2g4-17), so 1,000 pairs is a half-width of about 2.8 points. The adoption rule needs the
lower bound above 0. A true edge of a couple of points, which is what stage 1 measured against the raw net, is then
adopted only some of the time; a true edge of about 4 points is adopted most of the time. n was not fixed in the
signed sentence. It is fixed here, before any game.

## Reading
`la2_gen4_fp.py verdict`. A pair scores the mean of its two games (win 1, tie 0.5). Δ = lookahead2 − incumbent over
the matching pairs. The 95% interval is mean ± 1.96 sd / √n. **ADOPT iff the unrounded lower bound is > 0; else KEEP.**
VERDICT.txt line 1 is `ADOPT` or `KEEP` (or `VOID` on the pair-count failure). Both absolute scores are reported with
their own pair-mean intervals. An iteration-check mismatch, a missing `ITERS_OK`, or fewer than 900 complete pairs on
an arm is a failure: `FAILED`, no adoption, the slot is released. An infrastructure void with no mismatch (no run
directory, or the lookahead harness failing with zero games) is replayed once with the same seed; a second void fails.

## Smoke, then main, one slot job
In the slot, before any main game: 4 games (2 pairs) of each arm at K = CONC = 4, seed `4261126smokeb1`. Pass =
`samepairs` prints `2 2 0`, both arms have `ITERS_OK`, and each has 2 complete pairs. Otherwise `FAILED` and the
1,000-pair games are not started.
Main: incumbent, then lookahead2, seed `4261126b1`. Job `ws-fastenv-la2g4fp`, partition training, 24 CPUs, 1 GPU,
64 GB, 48 h. Code is the stage-1 tree `council/la2-gen4/code` copied to `council/la2-gen4-fp/code`, plus
`NS_DUP_GROUP` defaulting to `^pa` in `netsearch_slot.sh` (unset, every earlier plan is unchanged) and
`la2_gen4_fp.py`. The chain checks the P3 launcher md5s, the gloria source hash P3 checked, the net md5, and the two
duplicate servers before the smoke.

## What the chain does not do
It does not change the gen4 bot by itself. `ADOPT` means main records lookahead2 as the gen4 bot. `KEEP` means the
incumbent stays. Council session 2 is separate and is not started by this job.
