# Results (every evaluation the project produced)

Compiled 2026-11-17 from a sweep of the cluster (`result.txt`, `RESULT*`, `RESULTS.txt`, `VERDICT*`, `READING.txt`,
`OVERALL.txt`, `analysis.txt`, `SKIP.txt`, `summary.txt` under `/vol/bitbucket/fr1226/gloria/runs` and every
`/vol/bitbucket/fr1226/porygon-ws-*`; list in `/vol/bitbucket/fr1226/porygon-thesis/resultfiles.txt`, 222 files, and
`aux-files.txt`), plus results quoted in `README.md` (and its git history), the stream HANDOFFs, `docs/netsearch/`,
`docs/paper/paper.tex` and memory. Machine-readable: `data/results.csv` (one row per result, same ids).

**Totals:** 238 rows, 71 pre-registered, 76 negative / null / inconclusive (26 negative, 45 null, 5 inconclusive). "Pre-registered" = the row names a PREREG file written before its first game (md5 as on the
cluster on 2026-11-17; `/vol/bitbucket/fr1226/porygon-thesis/prereg-md5.txt`). Rows marked `info` are measurements
without a decision rule, constituents of pooled rows, or diagnostics.

**Conventions.** `[M]` measured, read from the named file; `[D]` derived (pooled or rearranged from measured
records, arithmetic shown); `[E]` estimate or assumption. Win rates are arm A's, in percent. Interval types:
- *pair-mean 95%* = mean of duplicate-pair scores ± 1.96·sd/√pairs (`methods.md` §Evaluation);
- *MUE* = median-unbiased estimate with its 95% stage-wise CI from a group-sequential test (Lan–DeMets; the naive mean is
  biased by up to ±0.9 points); these are internal go/no-go tests (user rule, 2026-11-09);
- *binomial per game* = p ± 1.96·√(p(1−p)/n) (early runs before the duplicate server, 2026-10-27).
Raw networks play at temperature 0.5 unless stated. "Pure gen9 search" = `search:none`, 4 × 1000 ms, stock evaluation.
Foul Play = pmariglia/foul-play at its default (2 sequential 1 s searches on one core; commit 8f541f8 for every
porygon-ws run). Our search spends 4 core-seconds per move, Foul Play 2.

## Headline standing (2026-11-17 16:30 UTC)

| generation | bot | vs Foul Play (95%, games) | vs our pure gen9 search | id |
|---|---|---|---|---|
| gen4 | **search + fitted leaf eval + v1@500M prior (the gen4 bot) at FIXED 200k (11-24)** | **59.50 [56.69, 62.31]** (1000) [M] | — | fp4-12 |
| gen4 | **raw v2 network R1b-F-cd@640M (T 0.5, no search) at FIXED 200k, same team pairs** | **59.85 [56.90, 62.80]** (1000) [M]; paired Δ vs the gen4 bot +0.35 [−3.57, +4.27] | — | v2g4-16 / v2g4-17 |
| gen4 | lookahead2 on R1b-F-cd@640M (δ 0.0025, K 8) vs that raw net (stage 1, 11-25). Not the gen4 bot | vs its raw net **52.28 [50.27, 54.28]** (2000) [M]; GO. Foul Play follow-up **KEEP** (ns-38) | — | ns-35 |
| gen4 | search + fitted leaf eval (eval_r1), v1 prior 0.25, 4 × 1 s | **59.19 [56.95, 61.43]** (1599) [D] | — | fp4-04 |
| gen4 | same, compute matched: ours 2 × 1 s / Foul Play 4 × 1 s | 57.84 [55.67, 60.02] / 58.36 [56.14, 60.59] [D] | — | fp4-05/06 |
| gen4 | search, stock eval (baseline) | 54.50 [52.96, 56.04] (3198) [D] | — | fp4-02 |
| gen4 | raw v2 network R1b-F@300M, no search | 55.6 [51.5, 59.7] (400, not confirmed at 1000) [M] | — | v2g4-10 |
| gen4 | raw v1 network @600M (T 0.5) | 46.2 [42.4, 50.0] (600) [M] | — | v1-25 |
| gen9 | raw v2 network G9q-cd@605M | **58.8 [55.9, 61.7]** (1000, CONFIRMED) [M] | 52.5 [49.6, 55.4] (1000, not confirmed) | g9q-17/16 |
| gen9 | raw v2 network G9q-cd@805M (deployment net 11-16 → 11-19) | **57.8 [55.0, 60.6]** (1000, CONFIRMED) [M]; 56.90 [53.94, 59.86] on the Stage 3 harness | **55.5 [52.7, 58.3]** (1000, Milestone 1 CONFIRMED) | g9q-24/23, ns-19 |
| gen9 | **lookahead2 on G9q-cd@2030M (δ 0.0025, K 8): the gen9 benchmark bot since 11-24 (LA2-2030 ADOPTED, non-inferior)** | **61.60 [58.80, 64.40]** at FIXED 200k (1000) [M] | vs lookahead2 on cd@1350 50.00 [47.05, 52.95] (1000) | ns-32/ns-31 |
| gen9 | lookahead2 on G9q-cd@1350M (δ 0.0075, K 8): benchmark bot 11-19 → 11-24 | not measured | vs lookahead2 on cd@805 51.20 [48.36, 54.04] (1000) | ns-26 |
| gen9 | **raw v2 network G9q-cd@2030M (deployment net since 11-23)** | **60.8 [57.9, 63.7]** at FIXED 200k iterations (1000, CONFIRMED) [M] | beats cd@1350 in-process 51.99 [50.40, 53.56] (MUE). cd@2700 not shown better (g9q-34) | g9q-32/31 |
| gen9 | raw v2 network G9q-cd@1350M (deployment net 11-19 → 11-23) | **59.1 [56.2, 62.0]** (906, CONFIRMED) [M] | beats cd@805 in-process 52.05 [50.45, 53.62] (MUE) | g9q-30/29 |
| gen9 | lookahead2 on G9q-cd@805M (δ 0.005, K 8): the gen9 benchmark bot 11-17 → 11-19 (LA2-H ADOPTED) | **58.20 [55.29, 61.11]** (1000) [M]; paired gain over its raw net +1.30 [−2.71, +5.31] NOT SHOWN | — (vs its raw net on cd@605: 53.17 [50.59, 55.73], Bet 1 GO); vs the previous benchmark hybrid **54.00 [51.18, 56.82]** | ns-18/20/14/24 |
| gen9 | hybrid H(δ 0.0212) + G9p-cd@104.71M (benchmark bot 11-11 → 11-17) | 56.2 [53.4, 59.0] (1000) [M] | 55.0 [52.0, 58.0] (1000) | ns-07/05 |
| gen9 | pure engine search (stock eval) | 51.6 [48.8, 54.4] (1000, Stage 3 harness) [M]; 51.72 [49.36, 54.08] (1508, gloria harness) [D] | — | ns-08, g9s-01 |

MissingNo.Zero reports Gen 9 scores of 71.4% raw and 81.2% with search against its own fixed-budget Foul Play benchmark.
Public ladder peaks of 2557 for Jaxcalibur and approximately 2341 for Foul Play imply a 77.6% expected score under the standard Elo formula if the ratings are comparable. They were observed separately. Treat 75% as a development milestone. A claim of parity requires matched head-to-head results.
[MissingNo.Zero](https://github.com/nickgreenquist/missingno-zero) · [Jaxcalibur ladder report](https://www.smogon.com/forums/threads/jaxcalibur-a-gen-9-randbats-bot-that-reached-1-on-the-ladder.3787537/)

**Pending at compilation:** G9-P4 later readings. Done since: ExIt-LA2 stage 1 HARMFUL (ns-27…29), LA2-1350 ADOPTED (ns-26), F1350 done (g9q-30), R1350 (g9q-29). Done since: fpcal (fpc-02…04), scale gate T1 (ns-25).
`$F` = `/vol/bitbucket/fr1226/porygon-ws-fastenv`, `$C` = `/vol/bitbucket/fr1226/porygon-ws-netv2`.

## Results by theme

### Benchmarks against Foul Play (all generations) (73 rows)

| id | date | question | A vs B | harness | games / pairs | A's win % [95%] | prereg (md5) | verdict | src |
|---|---|---|---|---|---|---|---|---|---|
| v1-06 | 2026-10-21 | search (v1@91M prior) vs Foul Play gen4 | SearchPlayer 4x1 s, v1@91M vs Foul Play gen4 | Foul Play gen4 (default: 2 states x 1 s, 1 core), gloria slurm_foulplay.sbatch | 204 | 49.0 [M] | - | ~even (baseline) | `README.md @ 7020fa8 (48% when Foul Play searched on 4 cores)` |
| v1-07 | 2026-10-21 | raw v1 net vs Foul Play gen4 | raw v1@91M vs Foul Play gen4 | Foul Play gen4 (default: 2 states x 1 s, 1 core), gloria slurm_foulplay.sbatch | 200 | 16.5 [M] | - | raw net far weaker | `README.md @ 7020fa8` |
| fp4-01 | 2026-10-27 | default search pooled (5 early runs, 400M-500M prior, no duplicate server yet) | SearchPlayer 4x1 s, prior 0.25, stock eval vs Foul Play gen4 | Foul Play gen4 (default: 2 states x 1 s, 1 core), gloria slurm_foulplay.sbatch | 1992 | 52.6 [50.4, 54.8] [D] | - | 4x Foul Play's compute; ~even (baseline) | `jobs 300964 301118 301192 301389 301388: 1048-944 (scan); README @ 02c5e57` |
| fp4-10 | 2026-10-27 | oracle revealed, old inference, stock eval | search + oracle revealed vs Foul Play gen4 | Foul Play gen4 (default: 2 states x 1 s, 1 core), gloria slurm_foulplay.sbatch | 400 / 200 | 61.25 [56.83, 65.67] [D] | - | old inference: +8.8 | `/vol/bitbucket/fr1226/porygon-thesis/pooled.txt (pool.py over results.jsonl/battles.jsonl); job 302020` |
| fp4-11 | 2026-10-27 | oracle all, old inference, stock eval | search + oracle all vs Foul Play gen4 | Foul Play gen4 (default: 2 states x 1 s, 1 core), gloria slurm_foulplay.sbatch | 399 / 200 | 65.38 [61.26, 69.49] [D] | - | old inference: +12.9 | `/vol/bitbucket/fr1226/porygon-thesis/pooled.txt (pool.py over results.jsonl/battles.jsonl); job 302021` |
| fp4-09 | 2026-10-31 | root PUCT c 2 pooled (2 runs) | search, prior 0, c_puct 2 vs Foul Play gen4 | Foul Play gen4 (default: 2 states x 1 s, 1 core), gloria slurm_foulplay.sbatch | 798 / 400 | 55.0 [51.76, 58.24] [D] | - | no change from default | `/vol/bitbucket/fr1226/porygon-thesis/pooled.txt (pool.py over results.jsonl/battles.jsonl); jobs 303471 304133` |
| fp4-02 | 2026-11-01 | stock-eval search baseline, new inference (8 runs) | search 4x1 s, prior 0.25, stock eval vs Foul Play gen4 | Foul Play gen4 (default: 2 states x 1 s, 1 core), gloria slurm_foulplay.sbatch | 3198 / 1600 | 54.5 [52.96, 56.04] [D] | - | baseline | `/vol/bitbucket/fr1226/porygon-thesis/pooled.txt (pool.py over results.jsonl/battles.jsonl); jobs 302802 303464-8 307044-5` |
| fp4-03 | 2026-11-03 | stock weights rescaled x2 | search, stock x2 vs Foul Play gen4 | Foul Play gen4 (default: 2 states x 1 s, 1 core), gloria slurm_foulplay.sbatch | 1594 / 800 | 54.47 [52.17, 56.76] [D] | - | rescaling alone: no gain | `/vol/bitbucket/fr1226/porygon-thesis/pooled.txt (pool.py over results.jsonl/battles.jsonl); jobs 309102-5` |
| fp4-04 | 2026-11-03 | fitted leaf evaluation (eval_r1 = fe x2) | search, fitted eval vs Foul Play gen4 | Foul Play gen4 (default: 2 states x 1 s, 1 core), gloria slurm_foulplay.sbatch | 1599 / 800 | 59.19 [56.95, 61.43] [D] | - | HEADLINE gen4: +4.7 +- 2.7 over stock | `/vol/bitbucket/fr1226/porygon-thesis/pooled.txt (pool.py over results.jsonl/battles.jsonl); jobs 308845-8 (README first reported 59.2 +- 1.1 @ c6b56b8)` |
| fp4-05 | 2026-11-06 | fitted eval, compute matched: ours 2x1 s | search 2x1 s, fitted vs Foul Play gen4 default | Foul Play gen4 (default: 2 states x 1 s, 1 core), gloria slurm_foulplay.sbatch | 1597 / 800 | 57.84 [55.67, 60.02] [D] | - | gain holds at Foul Play's compute | `/vol/bitbucket/fr1226/porygon-thesis/pooled.txt (pool.py over results.jsonl/battles.jsonl); jobs 380872/4/6/8` |
| fp4-06 | 2026-11-06 | fitted eval, Foul Play given 4x1 s (--fp-parallelism 2) | search 4x1 s, fitted vs Foul Play 4x1 s | Foul Play gen4 (default: 2 states x 1 s, 1 core), gloria slurm_foulplay.sbatch | 1605 / 804 | 58.36 [56.14, 60.59] [D] | - | doubling Foul Play does not close the gap | `/vol/bitbucket/fr1226/porygon-thesis/pooled.txt (pool.py over results.jsonl/battles.jsonl); jobs 380873/5/7/9` |
| fp4-07 | 2026-11-08 | oracle: true sets of revealed mons (fitted eval) | search + oracle revealed vs Foul Play gen4 | Foul Play gen4 (default: 2 states x 1 s, 1 core), gloria slurm_foulplay.sbatch | 800 / 400 | 62.12 [58.88, 65.37] [D] | - | inference ceiling +2.9 +- 3.9 | `/vol/bitbucket/fr1226/porygon-thesis/pooled.txt (pool.py over results.jsonl/battles.jsonl); jobs 592909 592911` |
| fp4-08 | 2026-11-08 | oracle: whole true team (fitted eval) | search + oracle all vs Foul Play gen4 | Foul Play gen4 (default: 2 states x 1 s, 1 core), gloria slurm_foulplay.sbatch | 799 / 400 | 64.44 [61.39, 67.48] [D] | - | +5.2 +- 3.7 | `/vol/bitbucket/fr1226/porygon-thesis/pooled.txt (pool.py over results.jsonl/battles.jsonl); jobs 592910 592912` |
| v1-24 | 2026-11-08 | raw v1 net vs Foul Play gen4 (default T) | raw v1@600M (301120) vs Foul Play gen4 (8f541f8) | netv2 foulplay-net harness | 600 / 300 | 44.8 [41.1, 48.5] [M] | - | raw v1 below Foul Play | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/foulplay-net-20261108-171126-688719/result.txt` |
| v1-25 | 2026-11-08 | raw v1 net vs Foul Play gen4 at T 0.5 | raw v1@600M T 0.5 vs Foul Play gen4 (8f541f8) | netv2 foulplay-net harness | 600 / 300 | 46.2 [42.4, 50.0] [M] | - | raw v1 below Foul Play | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/foulplay-net-20261108-194529-701384/result.txt` |
| v2g9-16 | 2026-11-10 | G9p@100M vs Foul Play gen9 | G9p@100M T 0.5 vs Foul Play gen9 | Foul Play gen9 (8f541f8, ms 1000, 1 core), netv2 fp9 harness | 400 / 200 | 47.0 [42.1, 51.9] [M] | - | info | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/foulplay-net-20261110-042109-843443/result.txt` |
| v2g9-17 | 2026-11-10 | G9p-cd vs Foul Play gen9 | G9p-cd T 0.5 vs Foul Play gen9 | Foul Play gen9 (8f541f8, ms 1000, 1 core), netv2 fp9 harness | 400 / 200 | 46.2 [41.6, 50.8] [M] | - | info | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/foulplay-net-20261110-163933-943190/result.txt` |
| ns-07 | 2026-11-11 | Stage 3b: hybrid H(0.0212) vs Foul Play gen9 | H(0.0212) + G9p-cd vs Foul Play gen9 (8f541f8) | fastenv Stage 3 slot harness (11 engine procs/side, 3 concurrent) vs Foul Play (NETSEARCH-3B-HARNESS) | 1000 / 500 | 56.2 [53.4, 59.0] [M] | docs/netsearch/NETSEARCH-PREREG.md + NETSEARCH-3B-HARNESS.md (5b2d8f16 (harness)) | hybrid = gen9 benchmark bot | `/vol/bitbucket/fr1226/porygon-ws-fastenv/runs/netsearch-stage3b-20261111-025822-1026613/result.txt` |
| ns-08 | 2026-11-11 | Stage 3b: pure gen9 search vs Foul Play gen9 | pure gen9 search vs Foul Play gen9 | fastenv Stage 3 slot harness (11 engine procs/side, 3 concurrent) vs Foul Play | 1000 / 500 | 51.6 [48.8, 54.4] [M] | docs/netsearch/NETSEARCH-PREREG.md (db59ec88 (file now incl. results)) | Q2: H - search +4.6 +- 3.9 [+0.7, +8.5] SUCCESS | `/vol/bitbucket/fr1226/porygon-ws-fastenv/runs/netsearch-stage3b-20261111-025822-1026613/result.txt` |
| g9q-14 | 2026-11-14 | raw G9q-cd@605M vs Foul Play gen9 (400 g) | G9q-cd@605M T 0.5 vs Foul Play gen9 | Foul Play gen9 (8f541f8, ms 1000, 1 core), netv2 fp9 harness | 400 / 200 | 57.5 [53.1, 61.9] [M] | rawfp/PREREG.txt (f0a508e3) | first raw net > Foul Play | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/rawfp/RESULTS.txt` |
| v2g4-10 | 2026-11-14 | raw R1b-F@300M vs Foul Play gen4 | raw R1b-F@300M T 0.5 vs Foul Play gen4 (8f541f8) | netv2 foulplay-net harness | 400 / 200 | 55.6 [51.5, 59.7] [M] | rawfp/PREREG.txt (f0a508e3) | raw gen4 net beats Foul Play (400 g, not confirmed at 1000) | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/rawfp/RESULTS.txt` |
| g9q-17 | 2026-11-15 | raw G9q-cd@605M vs Foul Play gen9 (1000 g) | G9q-cd@605M T 0.5 vs Foul Play gen9 | Foul Play gen9 (8f541f8, ms 1000, 1 core), netv2 fp9 harness | 1000 / 500 | 58.8 [55.9, 61.7] [M] | conf605/PREREG.txt (517b679c) | CONFIRMED (lower > 50%) | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/conf605/RESULTS.txt` |
| g9q-24 | 2026-11-16 | raw G9q-cd@805M vs Foul Play gen9 (1000 g, seed 8800222) | G9q-cd@805M T 0.5 vs Foul Play gen9 | Foul Play gen9 (8f541f8, ms 1000, 1 core), netv2 fp9 harness | 1000 / 500 | 57.8 [55.0, 60.6] [M] | conf800/PREREG.txt (c6a38724) | CONFIRMED (= cd@605 within noise) | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/conf800/RESULTS.txt` |
| g9q-30 | 2026-11-19 | raw G9q-cd@1350M vs Foul Play gen9 (F1350, seed 8135222) | G9q-cd@1355.04M T 0.5 vs Foul Play gen9 | Foul Play gen9 (8f541f8, ms 1000, 1 core), netv2 fp9 harness; 2 of 20 FP instances stopped accepting after 4–5 games | 906 / 453 | 59.1 [56.2, 62.0] [M] | g9q-cd1350/PREREG.txt (342e63f8) | CONFIRMED | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/conf1350/RESULTS.txt` |
| g9q-32 | 2026-11-23 | raw G9q-cd@2030M vs Foul Play gen9 at FIXED 200k iterations (F2030, seed 8203222) | G9q-cd@2035.04M T 0.5 vs Foul Play gen9 @200k | fp9 harness + wsp fixed-iteration launcher, ITERS_OK | 1000 / 500 | **60.8 [57.9, 63.7]** [M] | g9q-cd2030/PREREG.txt (7a68bf3e) | CONFIRMED | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/conf2030/RESULTS.txt` |
| fp4-12 | 2026-11-24 | Council P3 (i): the incumbent gen4 bot vs Foul Play gen4 at FIXED 200k | search + fitted eval + v1@500M prior (fp4-04 config) vs Foul Play gen4 @200k | wsp gen4 fixed-iteration launcher (ITERS_OK) + gloria vs_foulplay | 1000 / 500 | **59.50 [56.69, 62.31]** [M] | P3-GEN4-PREREG.md (a8e0d1ff) | measurement (gen4 headline at the fixed yardstick) | `/vol/bitbucket/fr1226/porygon-ws-wsp/council/p3-gen4/VERDICT.txt` |
| v2g4-16 | 2026-11-24 | Council P3 (ii): raw R1b-F-cd@640M vs Foul Play gen4 at FIXED 200k (same pairs) | raw R1b-F-cd@640.04M T 0.5 vs Foul Play gen4 @200k | wsp gen4 fixed-iteration launcher (ITERS_OK) + netv2 vs_foulplay | 1000 / 500 | **59.85 [56.90, 62.80]** [M] | P3-GEN4-PREREG.md (a8e0d1ff) | measurement; short 51.5% vs long 62.8% | `/vol/bitbucket/fr1226/porygon-ws-wsp/council/p3-gen4/VERDICT.txt` |
| ns-18 | 2026-11-17 | LA2-FP: lookahead2(cd@805, d 0.005) vs Foul Play gen9 | lookahead2 on G9q-cd@805M vs Foul Play gen9 (8f541f8) | fastenv Stage 3 slot harness (11 engine procs/side, 3 concurrent) vs Foul Play | 1000 / 500 | 58.2 [55.29, 61.11] [M] | LA2-FP-PREREG.md (1173284f) | Q1 headline | `/vol/bitbucket/fr1226/porygon-ws-fastenv/runs/la2-fp/VERDICT.txt` |
| ns-19 | 2026-11-17 | LA2-FP arm 2: raw cd@805 vs Foul Play gen9 (same pairs) | raw G9q-cd@805M T 0.5 vs Foul Play gen9 | fastenv Stage 3 slot harness (11 engine procs/side, 3 concurrent) vs Foul Play | 1000 / 500 | 56.9 [53.94, 59.86] [M] | LA2-FP-PREREG.md (1173284f) | positive | `/vol/bitbucket/fr1226/porygon-ws-fastenv/runs/la2-fp/VERDICT.txt` |

Per-run constituents (46 gloria runs; each [M] from its `analysis.txt` unless marked [D]; the arm's network is not logged, see the note below):

| job | date | config (non-default `SearchPlayer` options) | games / pairs | win % [95%] | outcome |
|---|---|---|---|---|---|
| 300964 | 2026-10-25 | v1 prior (net not logged), default | 398 | 55.0 [50.1, 59.9] [D] | info |
| 301118 | 2026-10-26 | v1 prior (net not logged), default | 398 | 51.8 [46.9, 56.7] [D] | info |
| 301119 | 2026-10-26 | v1 prior (net not logged), value_weight=0.5 | 398 | 49.7 [44.8, 54.6] [D] | null: no gain |
| 301192 | 2026-10-26 | v1 prior (net not logged), default | 400 | 51.2 [46.3, 56.1] [D] | info |
| 301388 | 2026-10-26 | v1 prior (net not logged), default | 400 / 200 | 54.4 [49.8, 59.0] [M] | info |
| 301389 | 2026-10-26 | v1 prior (net not logged), default | 400 / 200 | 50.6 [45.9, 55.3] [M] | info |
| 301735 | 2026-10-27 | v1 prior (net not logged), prior_weight=1.0 | 400 / 200 | 49.6 [45.3, 53.9] [M] | null: no gain |
| 302020 | 2026-10-27 | v1 prior (net not logged), oracle=revealed | 400 / 200 | 61.3 [56.9, 65.7] [M] | info |
| 302021 | 2026-10-27 | v1 prior (net not logged), oracle=all | 400 / 200 | 65.4 [61.3, 69.5] [M] | info |
| 302022 | 2026-10-27 | v1 prior (net not logged), prior_weight=0.5 oracle=None | 400 / 200 | 54.2 [49.7, 58.7] [M] | null: no gain |
| 302802 | 2026-10-28 | v1 prior (net not logged), oracle=None | 400 / 200 | 50.7 [46.5, 54.9] [M] | info |
| 302877 | 2026-10-28 | v1 prior (net not logged), samples=8 oracle=None | 400 / 200 | 53.6 [49.3, 57.9] [M] | null: no gain |
| 303464 | 2026-10-29 | v1 prior (net not logged), oracle=None | 400 / 200 | 52.2 [47.9, 56.5] [M] | info |
| 303465 | 2026-10-29 | v1 prior (net not logged), oracle=None | 400 / 200 | 57.5 [53.2, 61.8] [M] | info |
| 303466 | 2026-10-29 | v1 prior (net not logged), oracle=None | 400 / 200 | 50.7 [46.5, 54.9] [M] | info |
| 303467 | 2026-10-29 | v1 prior (net not logged), oracle=None | 400 / 200 | 56.2 [51.9, 60.5] [M] | info |
| 303468 | 2026-10-29 | v1 prior (net not logged), oracle=None | 400 / 200 | 57.8 [53.0, 62.6] [M] | info |
| 303471 | 2026-10-29 | v1 prior (net not logged), prior_weight=0.0 c_puct=2.0 oracle=None | 400 / 200 | 56.4 [51.8, 61.0] [M] | info |
| 303472 | 2026-10-29 | v1 prior (net not logged), prior_weight=0.0 c_puct=8.0 oracle=None | 400 / 200 | 53.2 [49.4, 57.0] [M] | null: no gain |
| 304133 | 2026-10-30 | v1 prior (net not logged), prior_weight=0.0 c_puct=2.0 oracle=None | 400 / 200 | 53.6 [49.0, 58.2] [M] | info |
| 307044 | 2026-10-31 | v1 prior (net not logged), oracle=None | 400 / 200 | 53.0 [48.7, 57.3] [M] | info |
| 307045 | 2026-10-31 | v1 prior (net not logged), oracle=None | 400 / 200 | 57.8 [53.5, 62.1] [M] | info |
| 307072 | 2026-10-31 | v1 prior (net not logged), root_game=sample oracle=None | 400 / 200 | 40.8 [36.3, 45.3] [M] | negative: -13 points: harmful |
| 307073 | 2026-10-31 | v1 prior (net not logged), root_game=max oracle=None | 400 / 200 | 52.9 [48.5, 57.3] [M] | null: no gain |
| 307076 | 2026-11-01 | v1 prior (net not logged), rm_gamma=0.1 oracle=None | 400 / 200 | 53.4 [49.1, 57.7] [M] | null: no gain |
| 307077 | 2026-11-01 | v1 prior (net not logged), root_game=sample rm_gamma=0.1 oracle=None | 400 / 200 | 41.8 [37.3, 46.3] [M] | negative: harmful |
| 308845 | 2026-11-03 | v1 prior (net not logged), eval_config=fe_x2.json oracle=None | 400 / 200 | 55.5 [50.9, 60.1] [M] | info |
| 308846 | 2026-11-03 | v1 prior (net not logged), eval_config=fe_x2.json oracle=None | 400 / 200 | 60.8 [56.1, 65.5] [M] | info |
| 308847 | 2026-11-03 | v1 prior (net not logged), eval_config=fe_x2.json oracle=None | 400 / 200 | 60.0 [55.6, 64.4] [M] | info |
| 308848 | 2026-11-03 | v1 prior (net not logged), eval_config=fe_x2.json oracle=None | 400 / 200 | 60.5 [56.3, 64.7] [M] | info |
| 309102 | 2026-11-03 | v1 prior (net not logged), eval_config=stock_x2.json oracle=None | 400 / 200 | 56.1 [51.7, 60.5] [M] | info |
| 309103 | 2026-11-03 | v1 prior (net not logged), eval_config=stock_x2.json oracle=None | 400 / 200 | 52.6 [48.0, 57.2] [M] | info |
| 309104 | 2026-11-03 | v1 prior (net not logged), eval_config=stock_x2.json oracle=None | 400 / 200 | 54.6 [49.9, 59.3] [M] | info |
| 309105 | 2026-11-03 | v1 prior (net not logged), eval_config=stock_x2.json oracle=None | 400 / 200 | 54.5 [49.8, 59.2] [M] | info |
| 380872 | 2026-11-06 | v1 prior (net not logged), samples=2 eval_config=eval_r1.json oracle=None | 400 / 200 | 54.6 [50.3, 58.9] [M] | info |
| 380873 | 2026-11-06 | v1 prior (net not logged), eval_config=eval_r1.json oracle=None | 402 / 201 | 61.4 [57.0, 65.8] [M] | info |
| 380874 | 2026-11-06 | v1 prior (net not logged), samples=2 eval_config=eval_r1.json oracle=None | 400 / 200 | 59.2 [54.7, 63.7] [M] | info |
| 380875 | 2026-11-06 | v1 prior (net not logged), eval_config=eval_r1.json oracle=None | 402 / 201 | 57.2 [52.8, 61.6] [M] | info |
| 380876 | 2026-11-06 | v1 prior (net not logged), samples=2 eval_config=eval_r1.json oracle=None | 400 / 200 | 56.8 [52.7, 60.9] [M] | info |
| 380877 | 2026-11-06 | v1 prior (net not logged), eval_config=eval_r1.json oracle=None | 402 / 201 | 58.7 [54.0, 63.4] [M] | info |
| 380878 | 2026-11-06 | v1 prior (net not logged), samples=2 eval_config=eval_r1.json oracle=None | 400 / 200 | 60.8 [56.3, 65.3] [M] | info |
| 380879 | 2026-11-06 | v1 prior (net not logged), eval_config=eval_r1.json oracle=None | 402 / 201 | 56.1 [51.8, 60.4] [M] | info |
| 592909 | 2026-11-08 | v1 prior (net not logged), eval_config=eval_r1.json oracle=revealed | 400 / 200 | 60.5 [55.9, 65.1] [M] | info |
| 592910 | 2026-11-08 | v1 prior (net not logged), eval_config=eval_r1.json oracle=all | 400 / 200 | 63.0 [58.6, 67.4] [M] | info |
| 592911 | 2026-11-08 | v1 prior (net not logged), eval_config=eval_r1.json oracle=revealed | 400 / 200 | 63.7 [59.1, 68.3] [M] | info |
| 592912 | 2026-11-08 | v1 prior (net not logged), eval_config=eval_r1.json oracle=all | 400 / 200 | 65.9 [61.7, 70.1] [M] | info |

### Gen4 search and the fitted leaf evaluation (engine and search-vs-search) (25 rows)

| id | date | question | A vs B | harness | games / pairs | A's win % [95%] | prereg (md5) | verdict | src |
|---|---|---|---|---|---|---|---|---|---|
| s4-01 | 2026-10-25 | one-turn value lookahead (v1 value) alone vs raw net | lookahead (v1@400M value) vs raw v1@400M | Showdown (slurm_search) | 300 | 53.3 [47.7, 58.9] [M] | - | not better than search | `README.md @ 1d4e2d6 (run dirs not kept)` |
| s4-02 | 2026-10-25 | value lookahead mixed 0.5 into the search vs the search | search + value_weight 0.5 vs search | Showdown | 300 | 53.7 [48.1, 59.3] [M] | - | no clear gain | `README.md @ 1d4e2d6` |
| s4-03 | 2026-10-25 | value lookahead replacing the engine search | lookahead only vs search | Showdown | 300 | 42.7 [37.1, 48.3] [M] | - | worse | `README.md @ 1d4e2d6` |
| s4-04 | 2026-10-27 | patched (durations) vs stock poke-engine, same search | search, patched engine vs search, stock engine (.venv-stock) | Showdown duplicate (slurm_search) | 400 / 200 | 49.1 [45.0, 53.2] [M] | - | neutral: a correctness fix | `/vol/bitbucket/fr1226/gloria/runs/search-20261027-010752-301447/analysis.txt` |
| s4-14a | 2026-11-01 | first leaf-eval fit arms vs stock (full) | evalfit_r1_full vs stock eval | engine self-play h2h | 5466 / 2733 | 50.02 [48.8, 51.2] [M] | - | exploratory scan; label mapping assumed = dir order [E] | `/vol/bitbucket/fr1226/gloria/runs/h2h-20261101-183553-307921/summary.txt` |
| s4-14b | 2026-11-01 | first leaf-eval fit arms vs stock (full_abs) | evalfit_r1_full_abs vs stock eval | engine self-play h2h | 5370 / 2685 | 54.34 [53.1, 55.5] [M] | - | exploratory scan; label mapping assumed = dir order [E] | `/vol/bitbucket/fr1226/gloria/runs/h2h-20261101-183553-307921/summary.txt` |
| s4-14c | 2026-11-01 | first leaf-eval fit arms vs stock (full_double) | evalfit_r1_full_double vs stock eval | engine self-play h2h | 5378 / 2689 | 46.08 [44.9, 47.3] [M] | - | exploratory scan; label mapping assumed = dir order [E] | `/vol/bitbucket/fr1226/gloria/runs/h2h-20261101-183553-307921/summary.txt` |
| s4-14d | 2026-11-01 | first leaf-eval fit arms vs stock (full_fe) | evalfit_r1_full_fe vs stock eval | engine self-play h2h | 5402 / 2701 | 46.43 [45.2, 47.6] [M] | - | exploratory scan; label mapping assumed = dir order [E] | `/vol/bitbucket/fr1226/gloria/runs/h2h-20261101-183553-307921/summary.txt` |
| s4-14e | 2026-11-01 | first leaf-eval fit arms vs stock (full_half) | evalfit_r1_full_half vs stock eval | engine self-play h2h | 5422 / 2711 | 33.01 [31.8, 34.2] [M] | - | exploratory scan; label mapping assumed = dir order [E] | `/vol/bitbucket/fr1226/gloria/runs/h2h-20261101-183553-307921/summary.txt` |
| s4-14f | 2026-11-01 | first leaf-eval fit arms vs stock (stock_k) | evalfit_r1_stock_k vs stock eval | engine self-play h2h | 5470 / 2735 | 59.87 [58.7, 61.1] [M] | - | exploratory scan; label mapping assumed = dir order [E] | `/vol/bitbucket/fr1226/gloria/runs/h2h-20261101-183553-307921/summary.txt` |
| s4-08 | 2026-11-02 | fitted eval scale k in engine self-play (300k iterations) | fitted fe x2 vs stock eval | engine self-play h2h (gloria h2h) | 1848 / 864 | 58.1 [55.9, 60.3] [M] | - | k 2 chosen | `/vol/bitbucket/fr1226/gloria/runs/h2h-20261102-120033-308347/summary.txt` |
| s4-09 | 2026-11-02 | fitted eval scale k (300k it.) | fitted fe x4 vs stock eval | engine self-play h2h | 1849 / 860 | 56.0 [53.8, 58.2] [M] | - | flat in k | `/vol/bitbucket/fr1226/gloria/runs/h2h-20261102-120033-308347/summary.txt` |
| s4-10 | 2026-11-02 | fitted eval scale k (300k it.) | fitted fe x8 vs stock eval | engine self-play h2h | 1863 / 876 | 56.8 [54.6, 59.0] [M] | - | flat in k | `/vol/bitbucket/fr1226/gloria/runs/h2h-20261102-120033-308347/summary.txt` |
| s4-13a | 2026-11-02 | leaf-eval arm vs stock at 20k iterations (fe_x2) | evalfit_r1_fe_x2 vs stock eval (scale 1) | engine self-play h2h (20k it.) | 5474 / 2737 | 59.61 [58.4, 60.8] [M] | - | arm label mapping assumed = dir order [E] | `/vol/bitbucket/fr1226/gloria/runs/h2h-20261101-214953-308079/summary.txt` |
| s4-13b | 2026-11-02 | leaf-eval arm vs stock at 20k iterations (fe_x4) | evalfit_r1_fe_x4 vs stock eval (scale 1) | engine self-play h2h (20k it.) | 5456 / 2728 | 62.01 [60.8, 63.2] [M] | - | arm label mapping assumed = dir order [E] | `/vol/bitbucket/fr1226/gloria/runs/h2h-20261101-214953-308079/summary.txt` |
| s4-13c | 2026-11-02 | leaf-eval arm vs stock at 20k iterations (full_x4) | evalfit_r1_full_x4 vs stock eval (scale 1) | engine self-play h2h (20k it.) | 5464 / 2732 | 64.48 [63.3, 65.6] [M] | - | arm label mapping assumed = dir order [E] | `/vol/bitbucket/fr1226/gloria/runs/h2h-20261101-214953-308079/summary.txt` |
| s4-13d | 2026-11-02 | leaf-eval arm vs stock at 20k iterations (stock_x2) | evalfit_r1_stock_x2 vs stock eval (scale 1) | engine self-play h2h (20k it.) | 5454 / 2727 | 62.41 [61.2, 63.6] [M] | - | arm label mapping assumed = dir order [E] | `/vol/bitbucket/fr1226/gloria/runs/h2h-20261101-214953-308079/summary.txt` |
| s4-13e | 2026-11-02 | leaf-eval arm vs stock at 20k iterations (stock_x4) | evalfit_r1_stock_x4 vs stock eval (scale 1) | engine self-play h2h (20k it.) | 5512 / 2756 | 65.02 [63.8, 66.2] [M] | - | arm label mapping assumed = dir order [E] | `/vol/bitbucket/fr1226/gloria/runs/h2h-20261101-214953-308079/summary.txt` |
| s4-05 | 2026-11-03 | fitted leaf eval (fe x2) vs stock eval, search vs search on Showdown | search, fitted eval fe_x2 vs search, stock eval | Showdown duplicate (slurm_search) | 800 / 400 | 55.0 [51.8, 58.2] [M] | - | fit not opponent-specific (paper quotes 54.9 +- 3.4 per game) | `/vol/bitbucket/fr1226/gloria/runs/search-20261102-220256-308659/analysis.txt` |
| s4-06 | 2026-11-04 | 4 determinizations vs 1 (fitted eval) | search 4 samples vs search 1 sample | Showdown duplicate | 400 / 200 | 53.1 [48.7, 57.5] [M] | - | info | `/vol/bitbucket/fr1226/gloria/runs/search-20261103-175503-309120/analysis.txt` |
| s4-07 | 2026-11-04 | network prior 0.25 vs none (gen4, fitted eval) | search prior 0.25 (v1) vs search prior 0 | Showdown duplicate | 800 / 400 | 53.8 [50.5, 57.1] [D] | - | prior helps (+3.8 +- 3.3) | `/vol/bitbucket/fr1226/gloria/runs/search-20261103-233119-309116/analysis.txt (prior-0 side 46.2 +- 3.3; 100 - 46.2)` |
| s4-11 | 2026-11-04 | luck-adjusted vs raw-outcome fit targets | raw-outcome fit (full fe) vs luck-adjusted fit | engine self-play h2h (300k it.) | 1834 / 857 | 52.1 [49.9, 54.3] [M] | - | luck adjustment brings nothing | `/vol/bitbucket/fr1226/gloria/runs/h2h-20261104-032420-309106/summary.txt` |
| s4-12 | 2026-11-04 | boost edits to the fitted eval (2 arms) | evalfit_wsp_boost_half / _matched vs fitted eval | engine self-play h2h | 3000 / 1500 | 49.3 [47.7, 50.9] [M] | - | no gain (second arm 49.8) | `/vol/bitbucket/fr1226/gloria/runs/h2h-20261104-064021-309108/summary.txt (arm order assumed = dir order [E])` |
| v2g4-11 | 2026-11-12 | gen4 search prior: R1b-F@150M vs v1@500M (prior test #1) | search + R1b-F@150M prior vs search + v1@500M prior | netv2 vs-search (Showdown, 21 workers) | 2000 / 1000 | 51.1 [49.1, 53.1] [M] | g4r1bf/SLOTTEST-PREREG.txt (b734530e) | inconclusive => keep v1 prior | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/vs-search-20261112-112250-1127715/result.txt` |
| v2g4-12 | 2026-11-16 | gen4 search prior test #2: R1b-F@300M vs v1@500M | search + R1b-F@300M prior vs search + v1@500M prior | netv2 vs-search (Showdown) | 2000 / 1000 | 51.9 [50.0, 53.8] [M] | g4r1bf/SLOTTEST2-PREREG.txt (5ee05392) | INCONCLUSIVE => keep v1@500M prior | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g4r1bf/slottest2/VERDICT.txt` |

### v1 PPO network (gen4, SB3, Oct 2026) (23 rows)

| id | date | question | A vs B | harness | games / pairs | A's win % [95%] | prereg (md5) | verdict | src |
|---|---|---|---|---|---|---|---|---|---|
| v1-01 | 2026-10-20 | raw v1 net vs poke-env baseline bots | v1 PPO @60M vs SimpleHeuristicsPlayer | training eval, Showdown | 200 | 83.5 [M] | - | ~thesis level (Wang: ~80% at 40M) | `README.md @ ab10bee (2026-10-20); no run file` |
| v1-02 | 2026-10-20 | raw v1 net vs poke-env baseline bots | v1 PPO @60M vs MaxBasePowerPlayer | training eval, Showdown | 200 | 95.0 [M] | - | positive | `README.md @ ab10bee` |
| v1-03 | 2026-10-20 | search player (v1@60M prior, 300 ms) vs raw net | SearchPlayer 300 ms vs raw v1@60M | Showdown | 200 | 75.0 [M] | - | search >> raw net | `README.md @ 9481474` |
| v1-04 | 2026-10-21 | later checkpoint vs earlier | v1@121M vs v1@101M | Showdown | 200 | 56.5 [M] | - | still improving | `README.md @ 11a925f` |
| v1-05 | 2026-10-21 | later checkpoint vs earlier | v1@121M vs v1@60M | Showdown | 200 | 60.0 [M] | - | positive | `README.md @ 11a925f` |
| v1-08 | 2026-10-25 | official ladder (gen4randombattle) | raw v1@60M vs ladder opponents | Showdown official ladder | 20 | 65.0 [D] | - | 13-7; accounts then bot-flagged | `README.md @ ef7884d (13-7; date = first README mention [E]); 13/20 = 65%` |
| v1-09 | 2026-10-25 | later checkpoint vs earlier | v1@300M vs v1@60M | Showdown | 400 | 71.5 [M] | - | positive | `README.md @ bb439b7` |
| v1-10 | 2026-10-25 | v1 vs heuristic | v1@300M vs SimpleHeuristicsPlayer | Showdown | 400 | 89.5 [M] | - | positive | `README.md @ bb439b7` |
| v1-11 | 2026-10-25 | later checkpoint vs earlier | v1@400M vs v1@300M | Showdown | 600 | 54.5 [M] | - | ~+30 Elo per 100M | `README.md @ bb439b7` |
| v1-12 | 2026-10-25 | expert iteration round 1 (9k search battles distilled) | distilled net (KL beta 3) vs its source net | Showdown |  | 50.5 [M] | - | at best tied its source | `README.md @ ef7884d` |
| v1-13 | 2026-11-05 | +40M PPO at the lr floor from 600M (control arm) | arm-ctrl 377837 final vs v1@600M (301120) | Showdown h2h (gloria slurm_h2h_nets) | 4000 | 50.0 [48.45, 51.55] [M] | - | no gain | `/vol/bitbucket/fr1226/gloria/runs/h2h-nets-20261106-011250-380681/summary.txt` |
| v1-14 | 2026-11-05 | embedding lr x30 (+40M from 600M) | arm-x30 371651 final vs v1@600M | Showdown h2h | 4000 | 50.6 [49.05, 52.15] [M] | - | no gain | `/vol/bitbucket/fr1226/gloria/runs/h2h-nets-20261105-161840-380661/summary.txt` |
| v1-15 | 2026-11-05 | embedding lr x300 (+40M from 600M) | arm-x300 371541 final vs v1@600M | Showdown h2h | 4000 | 48.5 [46.95, 50.05] [M] | - | no gain | `/vol/bitbucket/fr1226/gloria/runs/h2h-nets-20261105-161840-380661/summary.txt` |
| v1-16 | 2026-11-08 | v1 600M vs 500M | v1@600M vs v1@500M | wsp h2h_dup (Showdown) | 400 / 200 | 51.1 [46.7, 55.5] [M] | - | no measurable gain | `/vol/bitbucket/fr1226/porygon-ws-wsp/out/h2h/676503/summary.txt` |
| v1-17 | 2026-11-08 | harness self-check (500M vs itself) | v1@500M vs v1@500M | wsp h2h_dup | 400 / 200 | 49.9 [45.5, 54.3] [M] | - | sanity | `/vol/bitbucket/fr1226/porygon-ws-wsp/out/h2h/676503/summary.txt` |
| v1-18a | 2026-11-08 | weight-space edit of v1@500M (switch-matchup key edit s1) | v1@500M + switch-matchup key edit s1 vs v1@500M | wsp h2h_dup | 4000 / 2000 | 49.9 [48.5, 51.3] [M] | - | no gain | `/vol/bitbucket/fr1226/porygon-ws-wsp/out/h2h/698101/summary.txt` |
| v1-18b | 2026-11-08 | weight-space edit of v1@500M (switch-matchup key edit s2) | v1@500M + switch-matchup key edit s2 vs v1@500M | wsp h2h_dup | 4000 / 2000 | 49.2 [47.8, 50.6] [M] | - | no gain | `/vol/bitbucket/fr1226/porygon-ws-wsp/out/h2h/698101/summary.txt` |
| v1-18c | 2026-11-08 | weight-space edit of v1@500M (switch-matchup key edit s3) | v1@500M + switch-matchup key edit s3 vs v1@500M | wsp h2h_dup | 4000 / 2000 | 45.9 [44.5, 47.3] [M] | - | harm | `/vol/bitbucket/fr1226/porygon-ws-wsp/out/h2h/698101/summary.txt` |
| v1-19 | 2026-11-08 | play temperature 0.5 vs default (v1@500M) | v1@500M T 0.5 vs v1@500M | wsp h2h_dup | 4000 / 2000 | 52.3 [50.9, 53.7] [M] | - | T 0.5 adopted for raw nets | `/vol/bitbucket/fr1226/porygon-ws-wsp/out/h2h/688986/summary.txt` |
| v1-20 | 2026-11-08 | SWA of late checkpoints | SWA(500M..600M) vs v1@600M | wsp h2h_dup | 4000 / 2000 | 50.0 [48.6, 51.4] [M] | - | no gain | `/vol/bitbucket/fr1226/porygon-ws-wsp/out/h2h/688986/summary.txt` |
| v1-21 | 2026-11-08 | SWA of late checkpoints | SWA(500M..600M) vs v1@500M | wsp h2h_dup | 4000 / 2000 | 50.8 [49.3, 52.3] [M] | - | no gain | `/vol/bitbucket/fr1226/porygon-ws-wsp/out/h2h/688986/summary.txt` |
| v1-22 | 2026-11-08 | L2H6 mean-ablation edit | v1@500M edited vs v1@500M | wsp h2h_dup | 4000 / 2000 | 50.6 [49.2, 52.0] [M] | - | no gain | `/vol/bitbucket/fr1226/porygon-ws-wsp/out/h2h/688986/summary.txt` |
| v1-23 | 2026-11-08 | L2H6 mean-ablation edit | v1@600M edited vs v1@600M | wsp h2h_dup | 4000 / 2000 | 50.4 [49.0, 51.8] [M] | - | no gain | `/vol/bitbucket/fr1226/porygon-ws-wsp/out/h2h/688986/summary.txt` |

### Gen9 port: pure engine search (20 rows)

| id | date | question | A vs B | harness | games / pairs | A's win % [95%] | prereg (md5) | verdict | src |
|---|---|---|---|---|---|---|---|---|---|
| g9s-04 | 2026-11-07 | gen9 fitted eval vs stock in engine self-play | fitted x2 vs stock | engine self-play h2h | 4000 | 60.2 [58.8, 61.6] [M] | - | engine-only over-predicts Showdown gain | `docs/paper/paper.tex (Generation 9 paragraph)` |
| g9s-05 | 2026-11-07 | gen9 stock x2 vs stock in engine self-play | stock x2 vs stock | engine self-play h2h | 4000 | 58.4 [57.0, 59.8] [M] | - | positive | `docs/paper/paper.tex` |
| g9s-01 | 2026-11-08 | gen9 pure search, stock eval (4 runs) | search:none 4x1 s, stock vs Foul Play gen9 | gloria slurm_foulplay --gen 9 | 1508 / 754 | 51.72 [49.36, 54.08] [D] | - | ~even | `/vol/bitbucket/fr1226/porygon-thesis/pooled.txt (pool.py over results.jsonl/battles.jsonl); jobs 515841/4/7/50` |
| g9s-02 | 2026-11-08 | gen9 pure search, stock x2 | search:none, stock x2 vs Foul Play gen9 | gloria slurm_foulplay --gen 9 | 1600 / 800 | 53.31 [51.04, 55.58] [D] | - | positive | `/vol/bitbucket/fr1226/porygon-thesis/pooled.txt (pool.py over results.jsonl/battles.jsonl); jobs 515842/5/8/51` |
| g9s-03 | 2026-11-08 | gen9 pure search, fitted eval_gen9_r1 x2 | search:none, fitted vs Foul Play gen9 | gloria slurm_foulplay --gen 9 | 1494 / 746 | 53.28 [50.93, 55.64] [D] | - | fit +1.6 +- 3.4 over stock: not measurable | `/vol/bitbucket/fr1226/porygon-thesis/pooled.txt (pool.py over results.jsonl/battles.jsonl); jobs 515843/6/9/52 (runs predate the sleep-count fix 006ff76)` |
| g9s-06 | 2026-11-09 | label teacher: G9p@17.5M prior in gen9 search vs pure search (500 ms) | search G9p prior 0.25, 4x500 ms vs search:none 4x500 ms | Showdown duplicate server (netv2 h2h) | 400 / 200 | 51.5 [47.0, 56.0] [M] | - | no gain from a weak prior | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/h2h-20261109-083010-770666/result.txt` |
| g9s-07 | 2026-11-09 | label teacher: more search time (1000 vs 500 ms) | search:none 4x1000 ms vs search:none 4x500 ms | Showdown duplicate server (netv2 h2h) | 400 / 200 | 53.5 [49.0, 58.0] [M] | - | not clearly better | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/h2h-20261109-100931-770666/result.txt` |

Per-run constituents (13 gloria runs; each [M] from its `analysis.txt` unless marked [D]; the arm's network is not logged, see the note below):

| job | date | config (non-default `SearchPlayer` options) | games / pairs | win % [95%] | outcome |
|---|---|---|---|---|---|
| 492059 | 2026-11-07 | prior_weight=0.0 eval_config=eval_gen9_r1.json oracle=None | 8 / 4 | 37.5 [13.0, 62.0] [M] | info |
| 515841 | 2026-11-07 | prior_weight=0.0 eval_config=stock oracle=None | 338 / 169 | 51.2 [46.0, 56.4] [M] | info |
| 515842 | 2026-11-07 | prior_weight=0.0 eval_config=gen9_stock_x2.json oracle=None | 400 / 200 | 55.0 [50.7, 59.3] [M] | info |
| 515843 | 2026-11-07 | prior_weight=0.0 eval_config=eval_gen9_r1.json oracle=None | 400 / 200 | 49.0 [44.7, 53.3] [M] | info |
| 515844 | 2026-11-07 | prior_weight=0.0 eval_config=stock oracle=None | 400 / 200 | 50.2 [45.5, 54.9] [M] | info |
| 515845 | 2026-11-07 | prior_weight=0.0 eval_config=gen9_stock_x2.json oracle=None | 400 / 200 | 53.5 [49.0, 58.0] [M] | info |
| 515846 | 2026-11-07 | prior_weight=0.0 eval_config=eval_gen9_r1.json oracle=None | 400 / 200 | 55.8 [51.4, 60.2] [M] | info |
| 515847 | 2026-11-07 | prior_weight=0.0 eval_config=stock oracle=None | 370 / 185 | 53.2 [48.6, 57.8] [M] | info |
| 515848 | 2026-11-07 | prior_weight=0.0 eval_config=gen9_stock_x2.json oracle=None | 400 / 200 | 53.5 [49.1, 57.9] [M] | info |
| 515849 | 2026-11-07 | prior_weight=0.0 eval_config=eval_gen9_r1.json oracle=None | 329 / 164 | 52.1 [46.9, 57.3] [M] | info |
| 515850 | 2026-11-07 | prior_weight=0.0 eval_config=stock oracle=None | 400 / 200 | 52.2 [47.8, 56.6] [M] | info |
| 515851 | 2026-11-08 | prior_weight=0.0 eval_config=gen9_stock_x2.json oracle=None | 400 / 200 | 51.2 [46.3, 56.1] [M] | info |
| 515852 | 2026-11-08 | prior_weight=0.0 eval_config=eval_gen9_r1.json oracle=None | 365 / 182 | 56.3 [51.3, 61.3] [M] | info |

### v2 network, gen4 (R1b / R1b-F) (12 rows)

| id | date | question | A vs B | harness | games / pairs | A's win % [95%] | prereg (md5) | verdict | src |
|---|---|---|---|---|---|---|---|---|---|
| v2g4-01 | 2026-11-09 | v2 net @17M (R1b handover) vs old v1 @46M | R1b @17M vs v1 @46M | Showdown duplicate server (netv2 h2h) | 1008 / 504 | 56.9 [54.0, 59.8] [M] | - | v2 ahead at 1/3 the steps | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/h2h-20261109-030957-718701/result.txt` |
| v2g4-02 | 2026-11-10 | R1b-F strength check @50M vs v1@46M | R1b-F @50M vs v1 @46M | Showdown duplicate server (netv2 h2h) | 1008 / 504 | 78.7 [76.3, 81.1] [M] | - | continue | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/h2h-20261110-060733-829660/result.txt` |
| v2g4-03 | 2026-11-10 | R1b-F @50M vs v1@500M (best v1) | R1b-F @50M vs v1 @500M | Showdown duplicate server (netv2 h2h) | 1008 / 504 | 49.8 [46.9, 52.7] [M] | - | null | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/h2h-20261110-061309-829660/result.txt` |
| v2g4-04 | 2026-11-11 | R1b-F strength check @100M vs v1@46M | R1b-F @100M vs v1 @46M | Showdown duplicate server (netv2 h2h) | 1008 / 504 | 77.0 [74.5, 79.5] [M] | - | continue | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/h2h-20261110-235543-829660/result.txt` |
| v2g4-05 | 2026-11-11 | R1b-F @100M vs v1@500M (best v1) | R1b-F @100M vs v1 @500M | Showdown duplicate server (netv2 h2h) | 1008 / 504 | 52.6 [49.7, 55.5] [M] | - | null | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/h2h-20261111-000022-829660/result.txt` |
| v2g4-06 | 2026-11-11 | R1b-F strength check @150M vs v1@46M | R1b-F @150M vs v1 @46M | Showdown duplicate server (netv2 h2h) | 1008 / 504 | 80.9 [78.6, 83.2] [M] | - | continue | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/h2h-20261111-183536-829660/result.txt` |
| v2g4-07 | 2026-11-11 | R1b-F @150M vs v1@500M (best v1) | R1b-F @150M vs v1 @500M | Showdown duplicate server (netv2 h2h) | 1008 / 504 | 56.4 [53.6, 59.2] [M] | - | passed >= 55% rule | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/h2h-20261111-184315-829660/result.txt` |
| v2g4-08 | 2026-11-14 | R1b-F strength check @300M vs v1@46M | R1b-F @300M vs v1 @46M | Showdown duplicate server (netv2 h2h) | 1008 / 504 | 84.6 [82.5, 86.7] [M] | g4r1bf/NOTES.txt (300M watch) (6ae5d289) | continue | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/h2h-20261114-154510-1136569/result.txt` |
| v2g4-09 | 2026-11-14 | R1b-F @300M vs v1@500M (best v1) | R1b-F @300M vs v1 @500M | Showdown duplicate server (netv2 h2h) | 1008 / 504 | 60.7 [58.1, 63.3] [M] | g4r1bf/NOTES.txt (300M watch) (6ae5d289) | >= 60% => candidate prior | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/h2h-20261114-154746-1136569/result.txt` |
| v2g4-13 | 2026-11-16 | R1b-F hold #1: guard trip @390.2M vs R1b-F@300M | R1b-F trip @390.2M vs R1b-F @300M | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 2000 / 1000 | 49.9 [47.9, 51.9] [M] | g4r1bf/HOLD-PREREG.txt (af0441c6) | CONTINUE (not clearly worse; not better) | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g4r1bf-hold1/VERDICT.txt` |
| v2g4-14 | 2026-11-17 | R1b-F hold #2: guard trip @437.7M vs R1b-F@300M | R1b-F trip @437.73M vs R1b-F @300.03M (T 0.5) | in-process fastenv simulator, duplicate pairs | 2000 / 1000 | 53.0 [51.0, 55.0] [M] | HOLD-PREREG.txt (af0441c6) | CONTINUE (better than @300M; hold #1 @390M was 49.9) | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g4r1bf-hold2/VERDICT.txt` |
| v2g4-15 | 2026-11-20 | R1b-F hold #3: guard trip @552.7M vs R1b-F@300M | R1b-F trip @552.68M vs R1b-F @300.03M (T 0.5) | in-process fastenv simulator (spd_h2h), duplicate pairs | 2000 / 1000 | 55.2 [53.2, 57.2] [M] | HOLD-PREREG.txt (af0441c6) | CONTINUE | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g4r1bf-hold3/VERDICT.txt` |
| v2g4-17 | 2026-11-24 | Council P3 (decides): raw R1b-F-cd − the gen4 bot, paired over the same Foul Play @200k team pairs | v2g4-16 − fp4-12 | paired difference | 500 pairs | +0.35 [−3.57, +4.27] points [M] | P3-GEN4-PREREG.md (a8e0d1ff) | **BUILD-LA2-GEN4** (rule Δ ≥ −2.0) | `/vol/bitbucket/fr1226/porygon-ws-wsp/council/p3-gen4/VERDICT.txt` |

### v2 network, gen9 (G9s, G9p, G9q milestones) (30 rows)

| id | date | question | A vs B | harness | games / pairs | A's win % [95%] | prereg (md5) | verdict | src |
|---|---|---|---|---|---|---|---|---|---|
| v2g9-01 | 2026-11-09 | G9 (=G9p, P1-init PPO) @25M vs P1, real Showdown | G9p @25M vs P1 | Showdown duplicate server (netv2 h2h) | 1008 / 504 | 65.7 [63.0, 68.4] [M] | - | RL improves on BC; validates in-process (65.9 +- 1.1) | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/h2h-20261109-115722-741849/result.txt` |
| v2g9-02 | 2026-11-09 | G9p handover (~13M) vs pure gen9 search | G9p ~13M vs pure gen9 search | pure gen9 search (search:none, 4 x 1000 ms, stock eval), netv2 vs-search harness (21 workers, 5 concurrent) | 400 / 200 | 35.8 [31.0, 40.6] [M] | - | info | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/vs-search-20261109-062535-770331/result.txt` |
| v2g9-03 | 2026-11-09 | G9s (from scratch) @25M vs pure gen9 search (seed 738164) | G9s (from scratch) @25M T 0.5 vs pure gen9 search | pure gen9 search (search:none, 4 x 1000 ms, stock eval), netv2 vs-search harness (21 workers, 5 concurrent) | 400 / 200 | 26.8 [22.6, 31.0] [M] | - | below 50% | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/vs-search-20261109-124045-784935/result.txt` |
| v2g9-04 | 2026-11-09 | G9p @25M vs pure gen9 search (seed 738164) | G9p @25M T 0.5 vs pure gen9 search | pure gen9 search (search:none, 4 x 1000 ms, stock eval), netv2 vs-search harness (21 workers, 5 concurrent) | 400 / 200 | 39.8 [35.2, 44.4] [M] | - | below 50% | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/vs-search-20261109-133546-784936/result.txt` |
| v2g9-05 | 2026-11-09 | G9s @50M vs pure gen9 search (seed 738164) | G9s @50M T 0.5 vs pure gen9 search | pure gen9 search (search:none, 4 x 1000 ms, stock eval), netv2 vs-search harness (21 workers, 5 concurrent) | 400 / 200 | 36.8 [31.8, 41.8] [M] | - | below 50% | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/vs-search-20261109-143347-801702/result.txt` |
| v2g9-06 | 2026-11-09 | G9p @50M vs pure gen9 search (seed 738164) | G9p @50M T 0.5 vs pure gen9 search | pure gen9 search (search:none, 4 x 1000 ms, stock eval), netv2 vs-search harness (21 workers, 5 concurrent) | 400 / 200 | 42.5 [38.2, 46.8] [M] | - | below 50% | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/vs-search-20261109-161806-824044/result.txt` |
| v2g9-07 | 2026-11-09 | G9p @100M vs pure gen9 search (seed 738164) | G9p @100M T 0.5 vs pure gen9 search | pure gen9 search (search:none, 4 x 1000 ms, stock eval), netv2 vs-search harness (21 workers, 5 concurrent) | 400 / 200 | 43.5 [39.1, 47.9] [M] | - | below 50% | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/vs-search-20261109-223729-839408/result.txt` |
| v2g9-09 | 2026-11-09 | G9s vs G9p step-matched @10M | G9s @10M vs G9p @10M | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 200 / 100 | 31.0 [25.29, 36.71] [M] | - | G9p > G9s SUCCESS (P1 init helps) | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/cmp/10M/RESULT.txt` |
| v2g9-10 | 2026-11-09 | G9s vs G9p @25M | G9s @25M vs G9p @25M | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 200 / 100 | 33.0 [27.39, 38.61] [M] | - | G9p > G9s SUCCESS | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/cmp/25M/RESULT.txt` |
| v2g9-11 | 2026-11-09 | G9s vs G9p @50M | G9s @50M vs G9p @50M | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 200 / 100 | 35.5 [29.07, 41.93] [M] | - | G9p > G9s SUCCESS | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/cmp/50M/RESULT.txt` |
| v2g9-12 | 2026-11-09 | G9s vs G9p, latest snapshots 11-09 12:19 | G9s latest vs G9p latest | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 1200 / 600 | 45.26 [42.56, 48.05] [D] | cmp/latest-20261109-1219/PREREG.txt (f341b9e0) | G9p > G9s SUCCESS (MUE 54.74 [51.95, 57.44]); G9s parked | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/cmp/latest-20261109-1219/RESULT.txt (A = 100 - B's MUE)` |
| v2g9-18 | 2026-11-09 | EMA weights vs raw weights (G9p @65.97M) | G9p EMA vs G9p raw | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 2000 / 1000 | 51.4 [49.4, 53.4] [M] | g9p-ema/PREREG.txt (63c9776d) | no clear gain | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9p-ema/h2h/RESULT.txt` |
| v2g9-08 | 2026-11-10 | G9s @75M vs pure gen9 search (seed 738164) | G9s @75M T 0.5 vs pure gen9 search | pure gen9 search (search:none, 4 x 1000 ms, stock eval), netv2 vs-search harness (21 workers, 5 concurrent) | 400 / 200 | 39.8 [35.3, 44.3] [M] | - | below 50% | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/vs-search-20261110-024824-843442/result.txt` |
| v2g9-13 | 2026-11-10 | lr-cooldown branch vs main run at matched steps | G9p-cd @104.71M vs G9p @105.01M | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 3400 / 1700 | 52.05 [50.42, 53.65] [M] | g9p-cd/PREREG-CD.txt (82bf7250) | SUCCESS: cooldown branches become deployment nets | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9p-cd/cmp/RESULT.txt` |
| v2g9-14 | 2026-11-10 | G9p-cd vs pure gen9 search (netsearch gate, seed 738164) | G9p-cd T 0.5 vs pure gen9 search | pure gen9 search (search:none, 4 x 1000 ms, stock eval), netv2 vs-search harness (21 workers, 5 concurrent) | 400 / 200 | 50.5 [46.0, 55.0] [M] | docs/netsearch/NETSEARCH-PREREG.md (gate) (db59ec88 (file now incl. results)) | gate PASSED (>= 45%) | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/vs-search-20261110-004830-845624/result.txt` |
| v2g9-15 | 2026-11-10 | G9p-cd vs pure gen9 search, 1000-g confirmation (new seed 738201) | G9p-cd T 0.5 vs pure gen9 search | pure gen9 search (search:none, 4 x 1000 ms, stock eval), netv2 vs-search harness (21 workers, 5 concurrent) | 1000 / 500 | 43.4 [40.6, 46.2] [M] | - | 400-g 50.5 not confirmed | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/vs-search-20261110-045726-864111/result.txt` |
| v2g9-19 | 2026-11-10 | actor-stream speed test (a) | --actor-stream --decoupled vs --no-overlap (2 arms) | trainer sps (A30) |  | 138.0 [M] | as-test/PREREG-A.txt (b0f82ddc) | GO to (b): 1.380x >= 1.25 | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/as-test/RESULT.txt` |
| v2g9-20 | 2026-11-10 | actor-stream per-sample non-inferiority (b), +5M from G9p@183M | arm B (actor-stream) vs arm A (sync) | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 4000 / 2000 | 50.0 [48.6, 51.4] [M] | as-test-b/PREREG-B.txt (f01783d2) | B PASSES (lower > 48%) => adopted | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/as-test-b/RESULT.txt` |
| v2g9-21 | 2026-11-10 | actor-stream long-horizon drift: G9p after +25M with actor-stream vs its start | D25 (actor-stream) vs D (start) | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 2000 / 1000 | 46.0 [44.0, 48.0] [M] | as-test-b/PREREG-DRIFT.txt (12043732) | drift (control 49.6 +- 2.0) => actor-stream REVERTED | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/as-test-b/drift/h2h/RESULT.txt` |
| v2g9-22 | 2026-11-10 | drift control: synchronous run over the same span | D vs Dm25 | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 2000 / 1000 | 49.6 [47.6, 51.6] [M] | as-test-b/PREREG-DRIFT.txt (12043732) | control | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/as-test-b/drift/control-h2h/RESULT.txt` |
| g9q-03 | 2026-11-11 | G9q @112.5M vs G9p @338.6M (3x steps) | G9q @112.53M vs G9p @338.55M | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 2000 / 1000 | 49.4 [47.4, 51.4] [M] | g9q-vs-g9p/PREREG.txt (7d65a559) | INCONCLUSIVE (G9q matches G9p at 1/3 the steps) | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9q-vs-g9p/READING.txt` |
| v2g9-23 | 2026-11-11 | G9p plateau: @265M vs @100M | G9p @265.03M vs G9p @100M | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 2000 / 1000 | 55.2 [53.2, 57.2] [M] | g9p-plateau/PREREG.txt (656af9ba) | STILL IMPROVING | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9p-plateau/READING.txt` |
| v2g9-24 | 2026-11-11 | G9p plateau: @265M vs @186M | G9p @265.03M vs G9p @186.08M | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 2000 / 1000 | 51.8 [49.8, 53.8] [M] | g9p-plateau/PREREG.txt (656af9ba) | INCONCLUSIVE | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9p-plateau/READING.txt` |
| g9q-13 | 2026-11-13 | re-freeze trigger: G9q-cd@305M vs G9p-cd (raw) | G9q-cd @305.04M vs G9p-cd @104.71M | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 400 / 200 | 59.55 [54.94, 63.96] [M] | REFREEZE-PREREG.md s2 + g9q-cd300/PREREG.txt (ad1911d2 / af9315a1) | trigger passes (>= 55%) | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9q-cd300/cmp/READING.txt` |
| g9q-15 | 2026-11-14 | raw G9q-cd@605M vs pure gen9 search (400 g, seed 738164) | G9q-cd@605M vs pure gen9 search | pure gen9 search (search:none, 4 x 1000 ms, stock eval), netv2 vs-search harness (21 workers, 5 concurrent) | 400 / 200 | 57.0 [52.5, 61.5] [M] | rawfp/PREREG.txt (f0a508e3) | >= 50% => propose 1000-g confirmation | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/rawfp/RESULTS.txt` |
| g9q-16 | 2026-11-15 | Milestone 1 attempt: raw G9q-cd@605M vs pure gen9 search (1000 g) | G9q-cd@605M vs pure gen9 search | pure gen9 search (search:none, 4 x 1000 ms, stock eval), netv2 vs-search harness (21 workers, 5 concurrent) | 1000 / 500 | 52.5 [49.6, 55.4] [M] | conf605/PREREG.txt (517b679c) | NOT CONFIRMED (+9.1 +- 3.9 over G9p-cd on the same pairs) | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/conf605/RESULTS.txt` |
| g9q-21 | 2026-11-15 | G9q still improving: cd@805 vs cd@605 | G9q-cd @805.03M vs G9q-cd @605.04M | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 2800 / 1400 | 52.46 [50.67, 54.22] [M] | g9q-cd800/PREREG.txt (1a1b9fa4) | IMPROVING | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9q-cd800/READING.txt` |
| g9q-23 | 2026-11-16 | Milestone 1: raw G9q-cd@805M vs pure gen9 search (1000 g, seed 8800111) | G9q-cd@805M T 0.5 vs pure gen9 search | pure gen9 search (search:none, 4 x 1000 ms, stock eval), netv2 vs-search harness (21 workers, 5 concurrent) | 1000 / 500 | 55.5 [52.7, 58.3] [M] | conf800/PREREG.txt (c6a38724) | CONFIRMED: raw net beats our search | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/conf800/RESULTS.txt` |
| g9q-29 | 2026-11-19 | G9q still improving: cd@1350 vs cd@805 (R1350) | G9q-cd @1355.04M vs G9q-cd @805.03M | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 3400 / 1700 | 52.05 [50.45, 53.62] [M] (naive 52.44, repeated CI [50.43, 54.45]) | g9q-cd1350/PREREG.txt (342e63f8) | IMPROVING (SUCCESS at look 17) | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9q-cd1350/READING.txt` |
| g9q-31 | 2026-11-23 | G9q still improving: cd@2030 vs cd@1350 (R2030) | G9q-cd @2035.04M vs G9q-cd @1355.04M | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 3600 / 1800 | 51.99 [50.40, 53.56] [M] (naive 52.22, repeated CI [50.25, 54.19]) | g9q-cd2030/PREREG.txt (7a68bf3e) | IMPROVING (SUCCESS at look 18) | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9q-cd2030/READING.txt` |

### v2 PPO recipe arms (one change each) (14 rows)

| id | date | question | A vs B | harness | games / pairs | A's win % [95%] | prereg (md5) | verdict | src |
|---|---|---|---|---|---|---|---|---|---|
| g9q-04 | 2026-11-12 | G9r (power-law lr decay) 25M harm guard vs G9q | G9r @25M vs G9q @25M | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 1800 / 900 | 49.86 [47.68, 52.17] [M] | g9r/PREREG.txt (ee69eb24) | no harm => continue | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9r/cmp/25M/READING.txt` |
| g9q-05 | 2026-11-12 | G9r-cd vs G9q-cd @50M (rule 2, decision of record) | G9r-cd @50M vs G9q-cd @50M | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 3200 / 1600 | 48.12 [45.04, 51.37] [M] | g9r/PREREG.txt + PREREG-CD50.txt (ee69eb24 / c0aa6045) | UNDECIDED (both FUTILITY) => no gain; G9r parked | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9r/cmp/cd50/READING.txt (all pairs 49.5 +- 1.6)` |
| g9q-06 | 2026-11-12 | G9r drift: @50M vs @25M | G9r @50M vs G9r @25M | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 1000 / 500 | 55.18 [52.22, 58.04] [M] | g9r/PREREG.txt (ee69eb24) | not degrading | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9r/cmp/drift50/READING.txt` |
| g9q-07 | 2026-11-12 | G9r raw @50M vs G9q raw @50M (informational) | G9r @50M vs G9q @50M | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 3200 / 1600 | 52.16 [50.52, 53.77] [M] | g9r/PREREG.txt (ee69eb24) | raw-vs-raw favours the lower-lr arm; cooled vs cooled decides | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9r/cmp/info50/READING.txt` |
| g9q-08 | 2026-11-12 | GAE lambda pre-check (noise/bias on G9q@45M rollouts) | lambda 0.5 vs lambda 0.754 | offline rollout statistics |  | lambda 0.5 picked (0.6 fails gain) [M] | g9t/lam/PREREG.txt (b37c83a6) | lambda 0.5 picked (0.6 fails gain) | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9t/lam/VERDICT.txt` |
| g9q-09 | 2026-11-14 | G9t (GAE lambda 0.5) 25M vs G9q | G9t @25M vs G9q @25M | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 2400 / 1200 | 49.9 [48.0, 51.8] [M] | g9t/PREREG.txt (e57b8ab4) | CONTINUE (both FUTILITY) | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9t/cmp/25M/READING.txt` |
| g9q-10 | 2026-11-14 | G9t-cd vs G9q-cd @50M (rule 2) | G9t-cd @50M vs G9q-cd @50M | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 4000 / 2000 | 48.1 [46.7, 49.5] [M] | g9t/PREREG.txt (e57b8ab4) | STOP: G9q-cd > G9t-cd SUCCESS (MUE 51.71 [50.25, 53.16]); G9t parked | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9t/cmp/cd50/READING.txt` |
| g9q-11 | 2026-11-14 | G9t drift: @50M vs @25M | G9t @50M vs G9t @25M | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 3800 / 1900 | 51.8 [50.4, 53.2] [M] | g9t/PREREG.txt (e57b8ab4) | CONTINUE | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9t/cmp/drift50/READING.txt` |
| g9q-12 | 2026-11-14 | G9t raw @50M vs G9q raw @50M (info) | G9t @50M vs G9q @50M | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 3800 / 1900 | 50.8 [49.3, 52.3] [M] | g9t/PREREG.txt (e57b8ab4) | info | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9t/cmp/info50/READING.txt` |
| g9q-18 | 2026-11-15 | seed variance: G9q2 (same recipe, new seed) vs G9q @25M | G9q2 @25M vs G9q @25M | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 2800 / 1400 | 50.2 [48.5, 51.9] [M] | g9q2/PREREG.txt (5d218a36) | both FUTILITY | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9q2/cmp/25M/READING.txt` |
| g9q-19 | 2026-11-16 | seed variance: G9q2 vs G9q @50M | G9q2 @50M vs G9q @50M | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 1600 / 800 | 50.7 [48.5, 52.9] [M] | g9q2/PREREG.txt (5d218a36) | both FUTILITY: seed variance < ~2 points | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9q2/cmp/OVERALL.txt` |
| g9q-20 | 2026-11-16 | bf16 autocast speed (A40, G9q recipe) | bf16 vs fp32 | trainer sps microbench (24 updates each) |  | 101.8 [M] | g9qbf/PREREG.txt (a77115fe) | SKIP (needs >= 1.15x): stay fp32 | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9qbf/SKIP.txt` |
| g9q-22 | 2026-11-16 | entropy schedule 0.01 -> 0.001 (G9qent), cooled vs cooled | G9qent-cd @880M vs G9q-cd @885M | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 3000 / 1500 | 50.64 [48.92, 52.48] [M] | g9qent/PREREG.txt (ecc8fe39) | NO GAIN (both FUTILITY) | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9qent/VERDICT.txt` |
| g9q-33 | 2026-11-25 | Council P1: own pre-Tera visibility (spec v2.2a) — fork E (v2.2a learner) vs fork C (v2.1), 30M + 5M cd each from G9q@2210M | E-cd vs C-cd (T 0.5) | in-process fastenv (spd_h2h_tera, per-side encoder routing), duplicate pairs | 8000 / 4000 | 50.65 [49.65, 51.65] [M] | P1-TERA-PREREG.md (088a5650) | **PARK** (not shown at 30M; not a kill) | `/vol/bitbucket/fr1226/porygon-ws-netv2/council/p1-tera/VERDICT.txt` |
| g9q-34 | 2026-11-27 | G9q-cd@2700 vs the deployment net cd@2030 (R2700) | G9q-cd@2705.06M vs G9q-cd@2035.04M (T 0.5) | in-process fastenv (netv2_cmp_step), duplicate pairs | 600 / 300 at the stopping look; 2400 / 1200 played | 47.09 [43.47, 50.91] [M] (MUE at look 3). All 1,200 pairs: 49.8 ± 1.8 | PREREG-cd2700.txt (76de12e7) | **NOT SHOWN** (FUTILITY both ways). cd@2030 stays; F2700 withdrawn | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9q-cd2700/READING.txt` |

### Human behaviour cloning and the data-quality lever (P1-P4, U7) (19 rows)

| id | date | question | A vs B | harness | games / pairs | A's win % [95%] | prereg (md5) | verdict | src |
|---|---|---|---|---|---|---|---|---|---|
| bc-01 | 2026-11-09 | v1-architecture BC vs v2 BC on the same human data (P1) | v1 BC (bc-gen9-p1-v1) vs v2 BC P1 (g9h-dmg-s2) | Showdown duplicate server (netv2 h2h) | 1008 / 504 | 22.4 [20.0, 24.8] [M] | - | v2 architecture far better | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/h2h-20261109-051040-738164/result.txt` |
| bc-02 | 2026-11-09 | v1 BC vs pure gen9 search | v1 BC P1 vs pure gen9 search | pure gen9 search (search:none, 4 x 1000 ms, stock eval), netv2 vs-search harness (21 workers, 5 concurrent) | 400 / 200 | 13.0 [9.8, 16.2] [M] | - | info | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/vs-search-20261109-051536-738164/result.txt` |
| bc-03 | 2026-11-09 | P1 (v2 BC, >=1900) vs pure gen9 search | P1 T 0.5 vs pure gen9 search | pure gen9 search (search:none, 4 x 1000 ms, stock eval), netv2 vs-search harness (21 workers, 5 concurrent) | 400 / 200 | 31.0 [26.7, 35.3] [M] | - | info | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/vs-search-20261109-034403-738164/result.txt` |
| bc-04 | 2026-11-09 | P1 vs Foul Play gen9 | P1 T 0.5 vs Foul Play gen9 | Foul Play gen9 (8f541f8, ms 1000, 1 core), netv2 fp9 harness | 400 / 200 | 33.8 [29.1, 38.5] [M] | - | info | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/foulplay-net-20261109-072606-763531/result.txt` |
| bc-05 | 2026-11-09 | data size: BC on 0.92M decisions (P1 size) vs P1 | BC vr-1pg (0.92M) vs P1 | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 2000 / 1000 | 48.7 [46.6, 50.8] [M] | p2cmp/PREREG.txt (bca99aeb) | info | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/p2cmp/vr1pg-vs-p1/RESULT.txt` |
| bc-06 | 2026-11-09 | data size: BC on P2 (2.29M) vs P1 | BC P2 vs P1 | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 2000 / 1000 | 52.8 [50.8, 54.8] [M] | p2cmp/PREREG.txt (bca99aeb) | more data helps | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/p2cmp/p2-vs-p1/RESULT.txt` |
| bc-07 | 2026-11-09 | data size: BC on P3 (7.05M) vs P1 | BC P3 vs P1 | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 2000 / 1000 | 59.6 [57.6, 61.6] [M] | p2cmp/PREREG-P3.txt (e7793ce9) | more data helps: P3 becomes the init | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/p2cmp/p3-vs-p1/RESULT.txt` |
| bc-09 | 2026-11-09 | BC-P3 vs G9p@100M (RL from P1) | BC P3 vs G9p@100M | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 2000 / 1000 | 36.9 [34.9, 38.9] [M] | p3-vs-g9p100/PREREG.txt (a2dadb1a) | RL >> BC | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/p3-vs-g9p100/h2h/RESULT.txt` |
| bc-12 | 2026-11-09 | search labels as BC targets (P2 fine-tuned on 4x500 ms search labels) vs P1 | BC P2ft (search labels) vs P1 | Showdown duplicate server (netv2 h2h) | 1008 / 504 | 34.9 [32.1, 37.7] [M] | - | search labels hurt | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/h2h-20261109-050133-718701/result.txt` |
| bc-13 | 2026-11-09 | human + search-label mix vs P1 | BC P2-mix vs P1 | Showdown duplicate server (netv2 h2h) | 1008 / 504 | 46.0 [43.1, 48.9] [M] | - | no gain | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/h2h-20261109-065627-718701/result.txt` |
| bc-14 | 2026-11-09 | search-label net at sharper T 0.28 vs P1 (sequential) | BC P2ft T 0.28 vs P1 T 0.5 | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 2800 / 1400 | 47.34 [45.49, 49.24] [D] | - | sequential design runs/cmp/seq-gain.json; P1 > P2ft SUCCESS (MUE 52.65 [50.76, 54.51]) | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/d1b-p2ft-t028-vs-p1/RESULT.txt (A est = 100 - 52.65)` |
| bc-08 | 2026-11-10 | BC-P3 vs pure gen9 search | BC P3 T 0.5 vs pure gen9 search | pure gen9 search (search:none, 4 x 1000 ms, stock eval), netv2 vs-search harness (21 workers, 5 concurrent) | 400 / 200 | 38.5 [34.2, 42.8] [M] | - | info | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/vs-search-20261110-015023-843802/result.txt` |
| g9q-01 | 2026-11-10 | human-init scale: G9q (P3 init) vs G9p (P1 init) @25M | G9q @25M vs G9p @25M | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 400 / 200 | 61.06 [55.77, 65.9] [M] | g9q/PREREG.txt (a64af3b2) | SUCCESS: bigger BC init carries through RL | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9q/cmp/25M/RESULT.txt` |
| g9q-02 | 2026-11-11 | human-init scale: G9q vs G9p @50M | G9q @50M vs G9p @50M | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 600 / 300 | 58.17 [53.78, 62.33] [M] | g9q/PREREG.txt (a64af3b2) | SUCCESS => G9q becomes the main gen9 run | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9q/cmp/50M/RESULT.txt` |
| bc-10 | 2026-11-12 | U7: rating quality at equal size (>=1500 uniform vs P3 >=1900) | BC U7 vs BC P3 | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 6000 / 3000 | 47.2 [46.0, 48.4] [M] | u7/PREREG.txt (067f4b39) | QUALITY MATTERS (P3 > U7) | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/u7/READING.txt` |
| bc-11 | 2026-11-12 | U7 vs P1 (informational) | BC U7 vs P1 | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 2000 / 1000 | 57.6 [55.6, 59.6] [M] | u7/PREREG.txt (067f4b39) | info | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/u7/u7-vs-p1/RESULT.txt` |
| bc-15 | 2026-11-16 | P4 data lever: BC-P4 (12.0M, own rating >=1900) vs BC-P3 | BC-P4 vs BC-P3 | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 2000 / 1000 | 49.95 [47.81, 52.23] [M] | p4/PREREG.txt (2479eb4f) | B1 both FUTILITY: within ~2 points (informational) | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/p4/bc/READING.txt` |
| g9q-25 | 2026-11-17 | P4 init: G9-P4 vs G9q step-matched @25M | G9-P4 @25M vs G9q @25M | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 4800 / 2400 | 51.45 [50.06, 52.87] [M] | p4/PREREG.txt (2479eb4f) | SUCCESS-P4 (informational) | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/p4/cmp/OVERALL.txt` |
| g9q-26 | 2026-11-17 | P4 init: G9-P4 vs G9q step-matched @50M (decides) | G9-P4 @50M vs G9q @50M | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 3800 / 1900 | 51.81 [50.31, 53.29] [M] | p4/PREREG.txt (2479eb4f) | CANDIDATE next main | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/p4/cmp/OVERALL.txt` |
| g9q-27 | 2026-11-17 | P4 init (informational): G9-P4 vs G9q step-matched @105M | G9-P4 @105.02M vs G9q @105.03M (T 0.5) | in-process fastenv simulator (spd_h2h), duplicate pairs | 4000 / 2000 | 51.8 [50.4, 53.2] [M] | rule fixed before the run (`QUESTION.txt`) | better, edge ≈ +1.8 pts (stable vs 25M / 50M) | `/vol/bitbucket/fr1226/porygon-ws-wsp/spd/p4-vs-g9q-105M-20261117` |
| g9q-28 | 2026-11-18 | P4 init (informational): G9-P4 vs G9q step-matched @245M | G9-P4 @245.04M vs G9q @245.00M (T 0.5) | in-process fastenv simulator (spd_h2h), duplicate pairs | 4000 / 2000 | 50.5 [49.1, 51.9] [M] | rule fixed before the run (`QUESTION.txt`) | not better: edge +1.8 → +0.5 pts (washing out) | `/vol/bitbucket/fr1226/porygon-ws-wsp/spd/p4-vs-g9q-245M-20261118` |
| bn-01 | 2026-11-18 | BIGNET E1A: 2×-wide BC net (D384L4, 11.6M) vs BC-P4 (5.8M), same data / recipe / steps | D384L4 vs BC-P4 (T 0.5) | spd_h2h on the GPU Dojo VM, duplicate pairs | 8000 / 4000 | 50.13 [49.09, 51.17] [M] | BIGNET-PREREG.md (4597222b) | NO DIFFERENCE SHOWN ⇒ stop at this size; held-out policy CE 1.13692 vs 1.13794 (−0.001) | `docs/thesis/data/bignet/RESULT.txt` |
| bn-02 | 2026-11-18 | BIGNET E2A (info): D384L4 at matched T4 step time vs BC-P4 | D384L4 @97k steps vs BC-P4 | same | 4000 / 2000 | 47.99 [46.56, 49.41] [M] | BIGNET-PREREG.md (4597222b) | bigger worse at matched compute | same |

### Network + search: hybrid, V3, lookahead2, NNUE, deepen (28 rows)

| id | date | question | A vs B | harness | games / pairs | A's win % [95%] | prereg (md5) | verdict | src |
|---|---|---|---|---|---|---|---|---|---|
| ns-01 | 2026-11-10 | Stage 1 offline: raw G9p-cd vs search, root-Q regret R | raw G9p-cd vs search (R per decision) | offline re-score, 501 positions |  | -1.72 [-1.97, -1.47] [M] | - | margin arms d 0.0212 / 0.0261 / 0.0358 | `docs/netsearch/NETSEARCH-PREREG.md Stage 1 ($F/netsearch/stage1-g9pcd-v2/)` |
| ns-02 | 2026-11-10 | Stage 2 tuning: hybrid H(d 0.0212) vs pure search | H(d 0.0212) + G9p-cd vs pure gen9 search | fastenv Stage 3 slot harness (11 engine procs/side, 3 concurrent) | 400 / 200 | 53.25 [48.69, 57.81] [M] | docs/netsearch/NETSEARCH-PREREG.md (db59ec88 (file now incl. results)) | d* = 0.0212, GO | `/vol/bitbucket/fr1226/porygon-ws-fastenv/runs/netsearch-stage2-20261110-102106-943438/result.txt (overrides 22.5%)` |
| ns-03 | 2026-11-10 | Stage 2 tuning: hybrid H(d 0.0261) vs pure search | H(d 0.0261) + G9p-cd vs pure gen9 search | fastenv Stage 3 slot harness (11 engine procs/side, 3 concurrent) | 400 / 200 | 48.75 [44.28, 53.22] [M] | docs/netsearch/NETSEARCH-PREREG.md (db59ec88 (file now incl. results)) | not selected | `/vol/bitbucket/fr1226/porygon-ws-fastenv/runs/netsearch-stage2-20261110-102106-943438/result.txt (overrides 19.6%)` |
| ns-04 | 2026-11-10 | Stage 2 tuning: hybrid H(d 0.0358) vs pure search | H(d 0.0358) + G9p-cd vs pure gen9 search | fastenv Stage 3 slot harness (11 engine procs/side, 3 concurrent) | 400 / 200 | 51.5 [47.06, 55.94] [M] | docs/netsearch/NETSEARCH-PREREG.md (db59ec88 (file now incl. results)) | not selected | `/vol/bitbucket/fr1226/porygon-ws-fastenv/runs/netsearch-stage2-20261110-102106-943438/result.txt (overrides 16.3%)` |
| ns-05 | 2026-11-11 | Stage 3a: hybrid H(0.0212) vs pure gen9 search (fixed n) | H(0.0212) + G9p-cd vs pure gen9 search | fastenv Stage 3 slot harness (11 engine procs/side, 3 concurrent) | 1000 / 500 | 55.0 [52.0, 58.0] [M] | docs/netsearch/NETSEARCH-PREREG.md (db59ec88 (file now incl. results)) | Q1 SUCCESS | `/vol/bitbucket/fr1226/porygon-ws-fastenv/runs/netsearch-stage3ac-20261110-171632-985078/result.txt` |
| ns-06 | 2026-11-11 | Stage 3c: raw G9p-cd vs pure search, same pairs | raw G9p-cd T 0.5 vs pure gen9 search | fastenv Stage 3 slot harness (11 engine procs/side, 3 concurrent) | 1000 / 500 | 48.05 [45.09, 51.01] [M] | docs/netsearch/NETSEARCH-PREREG.md (db59ec88 (file now incl. results)) | Q3 paired 3a - 3c = +7.0 +- 4.2 | `/vol/bitbucket/fr1226/porygon-ws-fastenv/runs/netsearch-stage3ac-20261110-171632-985078/result.txt` |
| ns-10 | 2026-11-12 | V3 gate P1: leaf-encoder parity | v3leaf encoder vs reference encoder | offline, 300 pairs |  | 100.0 [M] | docs/netsearch/V3-GATES-PREREG.md (3407619d (pre-results)) | PASS (A agree 1.000, mean dP 1.9e-4) | `docs/netsearch/V3-GATES-PREREG.md Results (job 1127567)` |
| ns-11 | 2026-11-12 | V3 gate P2: leaves per decision on the slot T4 | Python V3, B 64 vs target >= 2,000 | bench, 90 decisions |  | 2048 [M] | docs/netsearch/V3-GATES-PREREG.md (3407619d (pre-results)) | PASS (forward 47% of wall) | `docs/netsearch/V3-GATES-PREREG.md Results` |
| ns-12 | 2026-11-12 | V3 I1: batched GPU leaf inference under slot contention | best: E16 B 384 vs target 35,300 leaves/s | T4 bench, 5,904 leaves |  | 7465 [M] | docs/netsearch/V3-I1-PREREG.md (b1d4fe17 (pre-results)) | FAIL => V3 parked | `docs/netsearch/V3-I1-PREREG.md Results (job 1135630)` |
| ns-09 | 2026-11-14 | re-freeze #1: H(G9q-cd@305, d 0.0172) vs H(G9p-cd) | H(G9q-cd@305) vs H(G9p-cd) benchmark bot | fastenv Stage 3 slot harness (11 engine procs/side, 3 concurrent) | 1000 / 500 | 50.7 [47.91, 53.49] [M] | docs/netsearch/REFREEZE-PREREG.md (ad1911d2) | NOT ADOPTED | `/vol/bitbucket/fr1226/porygon-ws-fastenv/refreeze1/VERDICT.txt` |
| ns-13 | 2026-11-15 | lookahead2 margin d* by the precision rule (cd@605) | lookahead2 vs raw net | offline study, 1,403 positions |  | d* = 0.01 [M] | docs/netsearch/LA2-BET1-PREREG.md (97c9b4e9) | d* = 0.01 | `git e874baf; $F/lookahead2/study-20261115/bench-all.txt` |
| ns-14 | 2026-11-16 | Bet 1: lookahead2(cd@605, d 0.01, K 8) vs the same raw net | lookahead2 on G9q-cd@605M vs raw G9q-cd@605M T 0.5 | fastenv slot harness on Showdown (lookahead2_slot), sequential 50 -> 54% | 1200 / 600 | 53.17 [50.59, 55.73] [M] | LA2-BET1-PREREG.md (97c9b4e9) | GO (overrides 16.3%; 0.85 s/decision) | `/vol/bitbucket/fr1226/porygon-ws-fastenv/runs/la2-bet1/VERDICT.txt` |
| ns-15 | 2026-11-16 | lookahead2 margin d* for cd@805 | lookahead2 on cd@805 vs raw cd@805 | offline study, 1,403 positions |  | d* = 0.005 [M] | LA2-DELTA800-PREREG.md (77ae985a) | d* = 0.005 | `/vol/bitbucket/fr1226/porygon-ws-fastenv/runs/la2-delta800/VERDICT.txt` |
| ns-16 | 2026-11-16 | NNUE gate 1: 155k CPU student vs teacher and evaluate() (set H, human, K 4 dets) | student AUC 0.714 vs evaluate() AUC 0.718 / teacher 0.748 | offline, 3,000 positions |  | FAIL (Bet 2 as designed stops) [M] | NNUE-GATE1-PREREG.md v2 (43f045da) | FAIL (Bet 2 as designed stops) | `/vol/bitbucket/fr1226/porygon-ws-fastenv/nnue/gate1/VERDICT.txt` |
| ns-17 | 2026-11-16 | NNUE gate 1 set S (self-play, true State) | student AUC 0.796 vs evaluate() 0.773 / teacher 0.834 | offline, 200,000 positions |  | c2 met, c1 not met [M] | NNUE-GATE1-PREREG.md v2 (43f045da) | c2 met, c1 not met | `/vol/bitbucket/fr1226/porygon-ws-fastenv/nnue/gate1/VERDICT.txt` |
| ns-20 | 2026-11-17 | LA2-FP Q2: paired gain of lookahead2 over the raw net vs Foul Play | lookahead2 - raw (points) vs  | paired per team pair | 2000 / 500 | 1.3 [-2.71, 5.31] [M] | LA2-FP-PREREG.md (1173284f) | NOT SHOWN | `/vol/bitbucket/fr1226/porygon-ws-fastenv/runs/la2-fp/VERDICT.txt` |
| ns-21 | 2026-11-17 | scale gate T2: lookahead2 vs deepen D1 (1,024 extra leaves) | lookahead2 (cd@805) vs deepen D1 | fastenv Stage 3 slot harness (11 engine procs/side, 3 concurrent) (helper, chain B), sequential 50 -> 54% | 600 / 300 | 49.13 [45.41, 53.21] [M] | SCALE-GATE-PREREG.md (9fd3960d) | FUTILITY: 1x not shown worse than lookahead2 (naive 48.50 [45.03, 51.97]) | `/vol/bitbucket/fr1226/porygon-ws-fastenv/runs/scale-gate/VERDICT-B.txt` |
| ns-22 | 2026-11-17 | scale gate T3 (info): raw net vs deepen D1 | raw cd@805 vs deepen D1 | fastenv Stage 3 slot harness (11 engine procs/side, 3 concurrent) (helper) | 400 / 200 | 46.17 [40.99, 52.01] [M] | SCALE-GATE-PREREG.md (9fd3960d) | FUTILITY (naive 44.00 [39.80, 48.20]) | `/vol/bitbucket/fr1226/porygon-ws-fastenv/runs/scale-gate/VERDICT-B.txt` |
| ns-24 | 2026-11-17 | LA2-H: lookahead2 vs the benchmark hybrid | lookahead2 on G9q-cd@805M (δ 0.005, K 8) vs H(δ 0.0212) + G9p-cd@104.71M | fastenv Stage 3 slot harness (11 engine procs/side, 3 concurrent) | 1000 / 500 | **54.00 [51.18, 56.82]** [M] | LA2-H-PREREG.md (ee8f1bd6) | **ADOPTED**: lookahead2 = gen9 benchmark bot | `/vol/bitbucket/fr1226/porygon-ws-fastenv/runs/la2-h/VERDICT.txt` |
| ns-25 | 2026-11-19 | scale gate T1 (decides): deepen D4 vs D1 | D4 (4,096 extra leaves) vs D1 (1,024), cd@805 | fastenv Stage 3 slot harness | 1200 / 600 | 51.72 [49.16, 54.40] [M] (median-unbiased) | SCALE-GATE-PREREG.md (9fd3960d) | **FUTILITY ⇒ FLAT: stop the route** | `/vol/bitbucket/fr1226/porygon-ws-fastenv/runs/scale-gate/VERDICT.txt` |
| ns-26 | 2026-11-19 | LA2-1350 adoption: lookahead2 on cd@1350 (δ* 0.0075) vs the benchmark bot lookahead2 on cd@805 | lookahead2 cd@1355.04M vs lookahead2 cd@805.03M | fastenv slot harness (Showdown), duplicate pairs | 1000 / 500 | 51.20 [48.36, 54.04] [M] | LA2-1350-PREREG.md (d2308e2e) | ADOPTED (NON-INFERIOR, margin 3) | `/vol/bitbucket/fr1226/porygon-ws-fastenv/runs/la2-1350/VERDICT.txt` |
| ns-27 | 2026-11-19 | ExIt-LA2 T1: cd@805 fine-tuned toward lookahead2's played policy (E) vs own-policy fine-tune (C) | E vs C (T 0.5) | in-process fastenv simulator (spd_h2h), duplicate pairs | 15848 / 7924 | 48.17 [47.47, 48.87] [M] | EXIT-LA2-PREREG.md (a8d0fb5d) | HARMFUL | `/vol/bitbucket/fr1226/porygon-ws-fastenv/runs/exit-la2/VERDICT.txt` |
| ns-28 | 2026-11-19 | ExIt-LA2 T2: E vs unmodified cd@805 (S) | E vs S (T 0.5) | in-process fastenv simulator (spd_h2h), duplicate pairs | 15834 / 7917 | 48.14 [47.45, 48.83] [M] | EXIT-LA2-PREREG.md (a8d0fb5d) | HARMFUL | `/vol/bitbucket/fr1226/porygon-ws-fastenv/runs/exit-la2/VERDICT.txt` |
| ns-29 | 2026-11-19 | ExIt-LA2 T3 (info): C vs S | C vs S (T 0.5) | in-process fastenv simulator (spd_h2h), duplicate pairs | 7854 / 3927 | 49.41 [48.46, 50.37] [M] | EXIT-LA2-PREREG.md (a8d0fb5d) | info | `/vol/bitbucket/fr1226/porygon-ws-fastenv/runs/exit-la2/VERDICT.txt` |
| ns-30 | 2026-11-24 | G9E exploiter E1: G9E-cd@100M (trained only vs frozen cd@1350) vs cd@1350 | G9E-cd @1460.08M vs cd@1355.04M (T 0.5) | in-process fastenv simulator (spd_h2h), duplicate pairs | 4000 / 2000 | 50.47 [49.05, 51.90] [M] | g9e/PREREG.txt (492fbaf3) | ROBUST | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9e/READING.txt` |
| ns-31 | 2026-11-24 | LA2-2030 adoption: lookahead2 on cd@2030 (δ* 0.0025) vs lookahead2 on cd@1350 | lookahead2 cd@2035.04M vs cd@1355.04M | fastenv slot harness (Showdown), duplicate pairs | 1000 / 500 | 50.00 [47.05, 52.95] [M] | LA2-2030-PREREG.md (5609a3f3) | ADOPTED (NON-INFERIOR) | `/vol/bitbucket/fr1226/porygon-ws-fastenv/runs/la2-2030/VERDICT.txt` |
| ns-32 | 2026-11-24 | Benchmark bot headline: lookahead2 on cd@2030 vs Foul Play at FIXED 200k | lookahead2 cd@2035.04M vs Foul Play gen9 @200k | fastenv slot harness + wsp fixed-iteration launcher, check OK | 1000 / 500 | **61.60 [58.80, 64.40]** [M] | LA2-2030-PREREG.md (5609a3f3) | measurement | `/vol/bitbucket/fr1226/porygon-ws-fastenv/runs/la2-2030/FP200.txt` |
| ns-33 | 2026-11-24 | Council P2 T1: ExIt with a soft completed-Q target (β 35.90, KL 0.05 nats) on ns-27's 120k positions (E′) vs the own-policy control (C) | E′ vs C (T 0.5) | in-process fastenv simulator (exit_la2.py eval), duplicate pairs | 7844 / 3922 | 50.20 [49.25, 51.16] [M] | P2-EXIT-SOFT-PREREG.md (52be887d) | **NO-GO**: no harm (cf. ns-27 48.17), no gain | `/vol/bitbucket/fr1226/porygon-ws-fastenv/council/p2-exit-soft/VERDICT.txt` |
| ns-34 | 2026-11-24 | Council P2 T2: E′ vs the unmodified parent cd@805 (S) | E′ vs S (T 0.5) | in-process fastenv simulator (exit_la2.py eval), duplicate pairs | 7850 / 3925 | 50.09 [49.11, 51.07] [M] | P2-EXIT-SOFT-PREREG.md (52be887d) | NO-GO (with ns-33): closes ExIt-LA2 in both forms | `/vol/bitbucket/fr1226/porygon-ws-fastenv/council/p2-exit-soft/VERDICT.txt` |
| ns-35 | 2026-11-25 | LA2-gen4 stage 1: lookahead2(R1b-F-cd@640M, δ* 0.0025, K 8, T 0.5) vs the same raw net | lookahead2 vs raw R1b-F-cd@640M T 0.5 | fastenv slot harness, gen4, duplicate pairs | 2000 / 1000 | **52.28 [50.27, 54.28]** [M] | LA2-GEN4-PREREG.md (283faf5f) | **GO** (lower 95% 50.268% > 50.0; overrides 20.8% of 76,124; fallbacks 0). Does not adopt the gen4 bot; that is the Foul Play follow-up | `/vol/bitbucket/fr1226/porygon-ws-fastenv/council/la2-gen4/VERDICT.txt` |
| ns-36 | 2026-11-27 | LA2-gen4 follow-up arm (i): the incumbent gen4 bot vs Foul Play gen4 at FIXED 200k (seed 4261126b1) | search + fitted eval + v1@500M prior vs Foul Play gen4 @200k | fastenv slot harness, gen4, ITERS_OK | 2000 / 1000 | 58.25 [56.26, 60.24] [M] | LA2-GEN4-FP-PREREG.md (beab81ec) | measurement (adoption-test arm) | `/vol/bitbucket/fr1226/porygon-ws-fastenv/council/la2-gen4-fp/VERDICT.txt` |
| ns-37 | 2026-11-27 | LA2-gen4 follow-up arm (ii): lookahead2(R1b-F-cd@640M, δ* 0.0025, K 8, T 0.5) vs Foul Play gen4 at FIXED 200k, same teams | lookahead2 vs Foul Play gen4 @200k | fastenv slot harness, gen4, ITERS_OK | 2000 / 1000 | 58.58 [56.54, 60.61] [M] | LA2-GEN4-FP-PREREG.md (beab81ec) | measurement (adoption-test arm) | `/vol/bitbucket/fr1226/porygon-ws-fastenv/council/la2-gen4-fp/VERDICT.txt` |
| ns-38 | 2026-11-27 | LA2-gen4 follow-up (decides): paired lookahead2 − incumbent over the same 1,000 Foul Play gen4 @200k team pairs | lookahead2 − gen4 search bot | paired difference | 2000 / 1000 | +0.33 [−2.56, +3.21] [M] | LA2-GEN4-FP-PREREG.md (beab81ec) | **KEEP** (ADOPT iff lower 95% > 0; lower −2.56). The gen4 bot stays the incumbent | `/vol/bitbucket/fr1226/porygon-ws-fastenv/council/la2-gen4-fp/VERDICT.txt` |
| la2-len1 | 2026-11-19 | LA2-FP by game length (post hoc, informational) | lookahead2 − raw vs Foul Play, paired, by team-pair mean length | LA2-FP games | 500 pairs | short (<25 turns, 133 pairs) −3.0 ± 7.7; long (367) +2.9 ± 4.7; short − long −5.9 ± 9.1 [M] | not pre-registered | lookahead2 does not fix the short-game weakness | `/vol/bitbucket/fr1226/porygon-ws-fastenv/analysis/la2-fp-by-length/result.txt` |
| ns-23 | 2026-11-17 | deepen microbench: wall time per decision at budget 1x / 4x / 8x | deepen b1024 / b4096 / b8192 vs lookahead2 0.94 s | 120 positions |  | 5.0 [M] | - | info | `/vol/bitbucket/fr1226/porygon-ws-fastenv/runs/dbench2-20261117/RESULT` |

### Calibration (harnesses, opponent strength, value) (5 rows)

| id | date | question | A vs B | harness | games / pairs | A's win % [95%] | prereg (md5) | verdict | src |
|---|---|---|---|---|---|---|---|---|---|
| cal-vm1 | 2026-11-17 | Cross-machine check of the in-process h2h: GPU Dojo VM vs cluster, same 2000 team pairs | G9-P4 @105.02M vs G9q @105.03M (T 0.5) | spd_h2h on the VM (T4, 4 vCPU, torch 2.15) | 4000 / 2000 | 52.4 [51.0, 53.8] [M] | - | agrees with the cluster's 51.8 [50.4, 53.2] (g9q-27); games not bit-identical | VM `~/val2000` |
| fpc-01 | 2026-11-19 | fpcal arm H: raw cd@805 vs Foul Play fixed 800k it./state | raw cd@805 vs Foul Play @800k | fp9 harness (fixed iterations), seed 8800222 | 972 / 486 | 54.9 [51.9, 57.9] [M] | fpcal PREREG (5a68f926) | measured (reading: fpc-04) | `/vol/bitbucket/fr1226/porygon-ws-wsp/fpcal/READING.txt` |
| fpc-02 | 2026-11-19 | fpcal info: T (210k) − H (800k), paired | points | paired per team pair | 486 pairs | +3.1 [−0.9, +7.1] [M] | fpcal PREREG (5a68f926) | n.s.; slope −3.0 pts per 4× FP budget [−7.2, +1.3] | same |
| fpc-03 | 2026-11-19 | fpcal arm L: raw cd@805 vs Foul Play fixed 50k it./state | raw cd@805 vs Foul Play @50k | fp9 harness (fixed iterations), seed 8800222 | 1000 / 500 | 61.3 [58.4, 64.2] [M] | fpcal PREREG (5a68f926) | measured | `/vol/bitbucket/fr1226/porygon-ws-wsp/fpcal/READING.txt` |
| fpc-04 | 2026-11-19 | **fpcal reading of record: L − H** | points, paired | paired per team pair | 486 pairs | **+6.4 [2.1, 10.7]** [M] | fpcal PREREG (5a68f926) | **SENSITIVE**: slope −3.2 pts per 4× Foul Play budget [−5.3, −1.1] | same |
| cal-01 | 2026-11-09 | in-process vs real Showdown: G9p@25M vs P1 | in-process 65.9 +- 1.1 (6000 g) vs Showdown 65.7 +- 2.7 (1008 g) | spd_h2h vs netv2 h2h |  | 0.2 [-2.8, 3.2] [M] | - | in-process valid (detects biases >= ~4 points); pre-registered by wsp (file not located) | `memory benchmark-method.md; Showdown side /vol/bitbucket/fr1226/porygon-ws-netv2/runs/h2h-20261109-115722-741849/result.txt` |
| cal-02 | 2026-11-09 | in-process vs real Showdown: P1 vs heuristic | in-process 78.8 +- 1.7 vs Showdown 80.0 +- 3.2 | spd_h2h vs Showdown |  | agree [M] | - | agree | `memory benchmark-method.md` |
| cal-03 | 2026-11-11 | harness offset: raw G9p-cd vs pure search, Stage 3 harness vs netv2 harness | 48.05 (Stage 3, 500 pairs) vs 43.4 (netv2, 500 pairs) | two harnesses, different pairs |  | 4.65 [D] | - | compare arms within one harness | `ns-06 minus v2g9-15` |
| cal-04 | 2026-11-16 | value calibration: v2 net P(win) vs evaluate() on held-out human positions | v2 net AUC 0.752 vs evaluate() AUC 0.718 | offline (NNUE step 2) |  | net is the better leaf [M] | - | net is the better leaf | `docs/netsearch/NNUE-LEAVES-NOTE.md line 16` |
| cal-05 | 2026-11-16 | fpcal: raw cd@805 vs Foul Play at fixed 50k / 800k iterations | raw cd@805 vs Foul Play L 50k / H 800k it. | Foul Play gen9, seed 8800222 | 2000 / 1000 | pending (job 1173956) [E] | wsp fpcal/PREREG.txt (5a68f926) | pending (job 1173956) | `/vol/bitbucket/fr1226/porygon-ws-wsp/fpcal/READING.txt (not yet written)` |

### Diagnostics (8 rows)

| id | date | question | A vs B | harness | games / pairs | A's win % [95%] | prereg (md5) | verdict | src |
|---|---|---|---|---|---|---|---|---|---|
| dg-04 | 2026-11-07 | oracle labels cannot judge the network (gen4) | oracle sided with search vs in 82% of net/search disagreements | offline oracle labels |  | methodological trap [M] | - | methodological trap | `docs/paper/paper.tex 'A methodological trap'` |
| dg-05 | 2026-11-08 | opponent set inference accuracy (gen4, fitted search runs) | whole set right 56-58% vs hidden item 82-88%, move 79-80%, ability 96-97% | benchmark decision logs (4 runs, ~200k samples each) |  | near ceiling [M] | - | near ceiling | `README.md / docs/paper/paper.tex` |
| dg-01 | 2026-11-16 | loss patterns: win rate vs Foul Play by game length (< 25 vs >= 25 turns) | raw cd@805 < 25 turns: 48.4% (353 g) vs >= 25 turns: 62.9% (647 g) | conf800 FP games | 1000 | edge is in long games; tactics weakness (<= +5 pts if fixed) [M] | - | edge is in long games; tactics weakness (<= +5 pts if fixed) | `/vol/bitbucket/fr1226/porygon-ws-wsp/losses/REPORT.md (md5 336c0f99)` |
| dg-02 | 2026-11-16 | loss patterns M1: cd@805 vs itself (logged) | cd@805 vs cd@805 | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 3000 / 1500 | 49.1 [47.6, 50.6] [M] | - | sanity | `/vol/bitbucket/fr1226/porygon-ws-wsp/losses/REPORT.md` |
| dg-03 | 2026-11-16 | loss patterns M2: cd@805 vs BC-P3 | cd@805 vs BC-P3 | in-process fastenv simulator (spd_h2h / netv2_cmp_step), duplicate pairs | 2000 / 1000 | 72.8 [71.0, 74.6] [M] | - | info | `/vol/bitbucket/fr1226/porygon-ws-wsp/losses/REPORT.md` |

**Note on the gloria benchmark networks.** Runs in `/vol/bitbucket/fr1226/gloria/runs/foulplay-*` do not log the prior
network or the commit (memory `benchmark-method.md`). [E] from the README history and the paper: the 400M v1 net
(`runs/20261024-135245-300664`) for job 300964 (2026-10-25); the 500M net (`runs/20261025-195826-301040`, the benchmark
default) from 2026-10-26 to 11-03; the 600M net (`runs/20261026-082356-301120`) for the compute-matched rows 380872–9
(paper.tex: "the 600M-step one in the compute-matched rows"; the paper itself flags the stock-eval rows as `\verify`).
The gen9 runs (515841–52) use no network (MODEL none, prior 0).

**Corrections (append-only).** ~~gen4 fitted eval vs Foul Play 59.2% ± 1.1% (README @ c6b56b8, 2026-11-03)~~ → 59.2% ±
2.2% (pair-mean 95% over 800 pairs; the ±1.1 was a standard error). ~~fitted search vs stock search 54.9% ± 1.6%~~
(README @ a571e75) → 55.0% ± 3.2% pair-mean (54.9 ± 3.4 per game in the paper; `search-20261102-220256-308659`).
Early pooled default search "52.6% ± 2.2%" (2026-10-27) is binomial per game: those five runs predate the duplicate
server. The README rows "R1b-F @150M vs v1@500M 56.4% ± 2.8%" and "R1b-F @100M 52.6%" match the files; G9r-cd "49.5% ±
1.6%" and G9t-cd "48.1% ± 1.4%" in the README are the all-pairs naive numbers, the decisions of record are the
sequential tests in rows g9q-05 / g9q-10.
| dg-06 | 2026-11-20 | VTG probe: value vs policy trunk-gradient norm (G9q recipe) | G9q-cd@1350 / G9q@1540M | fixed weights, fresh self-play rollouts | 100 / 240 minibatches | value/policy 3.8% [3.5, 4.3] (cd@1350), 2.8% [2.5, 3.1] (@1540M) [M] | - | no value swamping ⇒ no G9v arm; clipping in 100% of minibatches | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/vtg-probe/RESULT.txt` |
| dg-07 | 2026-11-21 | Win rate vs Foul Play by game length, raw cd@1350 | < 25 vs ≥ 25 turns | F1350 games | 905 | 51.3 [45.7, 56.9] vs 63.0 [59.1, 66.8] [D] (cd@805: 48.4 / 62.9) | - | short-game gap persists | `$C/runs/foulplay-net-20261119-124055-1238699/results.jsonl` |
| dg-08 | 2026-11-23 | Win rate vs Foul Play by game length, raw cd@2030 (fixed 200k) | < 25 vs ≥ 25 turns | F2030 games | 1000 | 53.4 [48.1, 58.6] vs 64.6 [60.9, 68.2] [D] | - | gap narrowing (48.4 → 51.3 → 53.4), persists | `/vol/bitbucket/fr1226/porygon-ws-wsp/fpcal/runs/foulplay-net-20261123-130543-1552777-200000/results.jsonl` |
| dg-09 | 2026-11-28 | P5 Step 0: speed-order and unlocked filter vs the v2.1 posterior | filtered vs unfiltered item distribution, and next equal-priority race under DamageFeatures.speed | cd@805 self-play logs, 3,000 games | 106,548 rows; 16,937 races | item TV ≥ 0.1 on 1.48% (1,582 / 106,548); next-race log-loss +0.00375 nats, lower endpoint −0.00043 [M] | 9e3a8de9 | **KILL** (rate < 2% and lower endpoint ≤ 0). Do not port the filter | `$W/council/p5-step0/VERDICT.txt` |

## Voided, failed or smoke runs (not results)
- Smokes (2–8 games, harness checks only): `$F/runs/netsearch-smoke-20261109-*-841429` (3), `netsearch-fpsmoke-20261110-
  171918-986503`, `netsearch-rfsmoke-20261113-104539-1141881`, `la2-presmoke-20261115`, `la2-bet1/smoke-run`,
  `la2-fp/smoke-run`, `la2-h/smoke-run`, `scale-gate/smoke-B-run`; `$C/runs/vs-search-20261112-021143-1127714` and
  `vs-search-20261115-175226-1172540` (8 games each); gloria `foulplay-20261107-025934-492059` (gen9, 8 games);
  `/vol/bitbucket/fr1226/porygon-ws-data/runs/evalnet-*-677193` (4-game dry runs of the data stream's eval wrappers);
  NNUE `gate1-smoke` (FAIL on 20k positions, superseded by gate 1).
- Void: F1350 attempt 1 (netv2 slot job 1228320, dove01), 11-19 11:56–12:32Z: Foul Play instance 0 timed out in its websocket
  handshake through the harness's 30-min restart loop (slow shared disk), no games; replayed unchanged with the same seed 8135222 as
  job 1238699 (`$C/runs/conf1350-void1/NOTES.txt`).
- Void: fpcal replay 1174394 arm L (50k), 11-19 00:24–00:55Z: a Foul Play instance timed out in its websocket handshake at
  start (slow-disk startup), no games; rerun with the same seed pending (`/vol/bitbucket/fr1226/porygon-ws-wsp/fpcal/arm-L.log`).
- Void: fpcal (wsp, job 1173956, PREREG 5a68f926), 11-17 16:21/16:23Z: both arms L (50k) and H (800k) FAILED the pre-registered
  iteration check — Foul Play ran 1,000 iterations per search, so the fixed-iteration launcher did not take effect; voided
  within ~2 min each, no games counted; the void was a false positive of the check (poke-engine's 1000-visit exit on single-option states); fixed check (ws/wsp f9eab4a), smoke 1174393 PASS 11-17 21:50Z (N 50k and 800k counts exact), replay 1174394 queued after the scale gate (`/vol/bitbucket/fr1226/porygon-ws-wsp/fpcal/void-1173956/`, `fpcal/NOTES.txt`).
- Void: `$C/runs/h2h-20261114-152241-1136569` ("no games": websocket-login hang, killed by the hang guard and replayed
  as `h2h-20261114-154510/154746-1136569`); R1b-F hold #1 T2 (Showdown, informational) "void".
- Failed / incomplete: gloria `foulplay-*-301121`, `-301734`, `-302004` (no results.jsonl); wsp harness tests
  `porygon-ws-wsp/spd/fproot/runs/*` (757215 53.0%/100 g, 762714 37.0%/100, 762977 36.7%/60, 828361 47.5%/60, 757217
  failed: Foul Play harness readiness tests for wsp's poll fix, not strength results).
- netv2 RL guard trips and park decisions are training events, recorded in `runs.md` / `timeline.md`.

## Negative and null results (part of the contribution)
Everything below either lost, tied within its pre-registered resolution, or failed its gate. Read with the
resolution in mind: 400-game runs are ±4.4–4.9 points; sequential gain tests resolve ~2 points (θ₁ 52%).

Main lessons, each backed by rows here:
1. **Search-side ideas that do not beat plain determinized MCTS against Foul Play (gen4):** 8 determinizations, root
   PUCT (c 2 / 8), regret matching, Bayesian root game (sampled: −13 points), prior weight 0.5 / 1.0, v1 value
   lookahead. Only the fitted leaf evaluation moved the number (+4.7 ± 2.7).
2. **Fitting the evaluation helps in gen4 but not measurably in gen9** (+1.6 ± 3.4 vs Foul Play although engine
   self-play said +10): engine-only head-to-heads over-predict Showdown gains under hidden information.
3. **v1 network training plateaued:** +40M at the lr floor, boosted embedding learning (×30, ×300), SWA, weight-space
   edits, expert iteration (distilled net tied its source).
4. **Search labels as targets hurt** (34.9% vs human BC); neither a weak prior nor 2× search time improved the teacher.
5. **v2 recipe arms that did not help (cooled vs cooled):** power-law lr anneal (G9r), GAE λ 0.5 (G9t, worse), entropy
   schedule (G9qent), bf16 (1.02× speed), EMA weights, actor-stream overlap (passed short non-inferiority, failed the
   25M drift check: 46.0 vs 49.6 control). Seed-to-seed variance at matched steps < ~2 points (G9q2).
6. **Raw-net gains did not always carry over:** G9p-cd's 50.5% vs search over 400 games fell to 43.4% over 1000; G9q-cd's
   in-process gain did not carry into the hybrid (re-freeze #1: 50.7%); cd@805 beat cd@605 net-vs-net but not vs Foul
   Play (57.8 vs 58.8); BC-P4 ≈ BC-P3.
7. **Depth routes that failed their gates:** V3 (GPU net in an MCTS tree: ~2,115 leaves/decision vs 10,000 needed),
   NNUE gate 1 (CPU student no better than evaluate() at determinized human leaves), lookahead2's paired gain vs Foul
   Play not shown (+1.3 ± 4.0), and deepen at 1× not better than lookahead2 (T2 FUTILITY).
8. **Gen4 search prior:** the stronger v2 net (R1b-F) as prior did not clearly beat the v1@500M prior (twice inconclusive).

| id | what | A's win % [95%] | outcome | verdict |
|---|---|---|---|---|
| v1-07 | raw v1 net vs Foul Play gen4 (raw v1@91M vs Foul Play gen4) | 16.5 | negative | raw net far weaker |
| s4-01 | one-turn value lookahead (v1 value) alone vs raw net (lookahead (v1@400M value) vs raw v1@400M) | 53.3 [47.7, 58.9] | null | not better than search |
| s4-02 | value lookahead mixed 0.5 into the search vs the search (search + value_weight 0.5 vs search) | 53.7 [48.1, 59.3] | null | no clear gain |
| s4-03 | value lookahead replacing the engine search (lookahead only vs search) | 42.7 [37.1, 48.3] | negative | worse |
| v1-12 | expert iteration round 1 (9k search battles distilled) (distilled net (KL beta 3) vs its source net) | 50.5 | null | at best tied its source |
| fpr-301119 | one-turn v1 value lookahead in the search (0.5) (SearchPlayer 4x1 s, v1 prior (net not logged), value_weight=0.5 vs Foul Play gen4) | 49.7 [44.8, 54.6] | null | no gain |
| fpr-301735 | network prior weight 1.0 (SearchPlayer 4x1 s, v1 prior (net not logged), prior_weight=1.0 vs Foul Play gen4) | 49.6 [45.3, 53.9] | null | no gain |
| fpr-302022 | network prior weight 0.5 (SearchPlayer 4x1 s, v1 prior (net not logged), prior_weight=0.5 oracle=None vs Foul Play gen4) | 54.2 [49.7, 58.7] | null | no gain |
| s4-04 | patched (durations) vs stock poke-engine, same search (search, patched engine vs search, stock engine (.venv-stock)) | 49.1 [45.0, 53.2] | null | neutral: a correctness fix |
| fpr-302877 | 8 determinizations instead of 4 (2x compute) (SearchPlayer 4x1 s, v1 prior (net not logged), samples=8 oracle=None vs Foul Play gen4) | 53.6 [49.3, 57.9] | null | no gain |
| fpr-303472 | root PUCT c 8 on the prior (SearchPlayer 4x1 s, v1 prior (net not logged), prior_weight=0.0 c_puct=8.0 oracle=None vs Foul Play gen4) | 53.2 [49.4, 57.0] | null | no gain |
| fp4-09 | root PUCT c 2 pooled (2 runs) (search, prior 0, c_puct 2 vs Foul Play gen4) | 55.0 [51.76, 58.24] | null | no change from default |
| fpr-307072 | Bayesian root game, sampled (SearchPlayer 4x1 s, v1 prior (net not logged), root_game=sample oracle=None vs Foul Play gen4) | 40.8 [36.3, 45.3] | negative | -13 points: harmful |
| fpr-307073 | Bayesian root game, argmax (SearchPlayer 4x1 s, v1 prior (net not logged), root_game=max oracle=None vs Foul Play gen4) | 52.9 [48.5, 57.3] | null | no gain |
| fpr-307076 | regret matching in the tree (rm_gamma 0.1) (SearchPlayer 4x1 s, v1 prior (net not logged), rm_gamma=0.1 oracle=None vs Foul Play gen4) | 53.4 [49.1, 57.7] | null | no gain |
| fpr-307077 | regret matching + sampled root game (SearchPlayer 4x1 s, v1 prior (net not logged), root_game=sample rm_gamma=0.1 oracle=None vs Foul Play gen4) | 41.8 [37.3, 46.3] | negative | harmful |
| fp4-03 | stock weights rescaled x2 (search, stock x2 vs Foul Play gen4) | 54.47 [52.17, 56.76] | null | rescaling alone: no gain |
| s4-11 | luck-adjusted vs raw-outcome fit targets (raw-outcome fit (full fe) vs luck-adjusted fit) | 52.1 [49.9, 54.3] | null | luck adjustment brings nothing |
| s4-12 | boost edits to the fitted eval (2 arms) (evalfit_wsp_boost_half / _matched vs fitted eval) | 49.3 [47.7, 50.9] | null | no gain (second arm 49.8) |
| v1-13 | +40M PPO at the lr floor from 600M (control arm) (arm-ctrl 377837 final vs v1@600M (301120)) | 50.0 [48.45, 51.55] | null | no gain |
| v1-14 | embedding lr x30 (+40M from 600M) (arm-x30 371651 final vs v1@600M) | 50.6 [49.05, 52.15] | null | no gain |
| v1-15 | embedding lr x300 (+40M from 600M) (arm-x300 371541 final vs v1@600M) | 48.5 [46.95, 50.05] | null | no gain |
| g9s-01 | gen9 pure search, stock eval (4 runs) (search:none 4x1 s, stock vs Foul Play gen9) | 51.72 [49.36, 54.08] | null | ~even |
| g9s-03 | gen9 pure search, fitted eval_gen9_r1 x2 (search:none, fitted vs Foul Play gen9) | 53.28 [50.93, 55.64] | null | fit +1.6 +- 3.4 over stock: not measurable |
| v1-16 | v1 600M vs 500M (v1@600M vs v1@500M) | 51.1 [46.7, 55.5] | null | no measurable gain |
| v1-18a | weight-space edit of v1@500M (switch-matchup key edit s1) (v1@500M + switch-matchup key edit s1 vs v1@500M) | 49.9 [48.5, 51.3] | null | no gain |
| v1-18b | weight-space edit of v1@500M (switch-matchup key edit s2) (v1@500M + switch-matchup key edit s2 vs v1@500M) | 49.2 [47.8, 50.6] | null | no gain |
| v1-18c | weight-space edit of v1@500M (switch-matchup key edit s3) (v1@500M + switch-matchup key edit s3 vs v1@500M) | 45.9 [44.5, 47.3] | negative | harm |
| v1-20 | SWA of late checkpoints (SWA(500M..600M) vs v1@600M) | 50.0 [48.6, 51.4] | null | no gain |
| v1-21 | SWA of late checkpoints (SWA(500M..600M) vs v1@500M) | 50.8 [49.3, 52.3] | null | no gain |
| v1-22 | L2H6 mean-ablation edit (v1@500M edited vs v1@500M) | 50.6 [49.2, 52.0] | null | no gain |
| v1-23 | L2H6 mean-ablation edit (v1@600M edited vs v1@600M) | 50.4 [49.0, 51.8] | null | no gain |
| v1-24 | raw v1 net vs Foul Play gen4 (default T) (raw v1@600M (301120) vs Foul Play gen4 (8f541f8)) | 44.8 [41.1, 48.5] | negative | raw v1 below Foul Play |
| v1-25 | raw v1 net vs Foul Play gen4 at T 0.5 (raw v1@600M T 0.5 vs Foul Play gen4 (8f541f8)) | 46.2 [42.4, 50.0] | negative | raw v1 below Foul Play |
| bc-12 | search labels as BC targets (P2 fine-tuned on 4x500 ms search labels) vs P1 (BC P2ft (search labels) vs P1) | 34.9 [32.1, 37.7] | negative | search labels hurt |
| bc-13 | human + search-label mix vs P1 (BC P2-mix vs P1) | 46.0 [43.1, 48.9] | negative | no gain |
| bc-14 | search-label net at sharper T 0.28 vs P1 (sequential) (BC P2ft T 0.28 vs P1 T 0.5) | 47.34 [45.49, 49.24] | negative | sequential design runs/cmp/seq-gain.json; P1 > P2ft SUCCESS (MUE 52.65 [50.76, 54.51]) |
| g9s-06 | label teacher: G9p@17.5M prior in gen9 search vs pure search (500 ms) (search G9p prior 0.25, 4x500 ms vs search:none 4x500 ms) | 51.5 [47.0, 56.0] | null | no gain from a weak prior |
| g9s-07 | label teacher: more search time (1000 vs 500 ms) (search:none 4x1000 ms vs search:none 4x500 ms) | 53.5 [49.0, 58.0] | null | not clearly better |
| v2g9-03 | G9s (from scratch) @25M vs pure gen9 search (seed 738164) (G9s (from scratch) @25M T 0.5 vs pure gen9 search) | 26.8 [22.6, 31.0] | negative | below 50% |
| v2g9-04 | G9p @25M vs pure gen9 search (seed 738164) (G9p @25M T 0.5 vs pure gen9 search) | 39.8 [35.2, 44.4] | negative | below 50% |
| v2g9-05 | G9s @50M vs pure gen9 search (seed 738164) (G9s @50M T 0.5 vs pure gen9 search) | 36.8 [31.8, 41.8] | negative | below 50% |
| v2g9-06 | G9p @50M vs pure gen9 search (seed 738164) (G9p @50M T 0.5 vs pure gen9 search) | 42.5 [38.2, 46.8] | negative | below 50% |
| v2g9-07 | G9p @100M vs pure gen9 search (seed 738164) (G9p @100M T 0.5 vs pure gen9 search) | 43.5 [39.1, 47.9] | negative | below 50% |
| v2g9-09 | G9s vs G9p step-matched @10M (G9s @10M vs G9p @10M) | 31.0 [25.29, 36.71] | negative | G9p > G9s SUCCESS (P1 init helps) |
| v2g9-10 | G9s vs G9p @25M (G9s @25M vs G9p @25M) | 33.0 [27.39, 38.61] | negative | G9p > G9s SUCCESS |
| v2g9-11 | G9s vs G9p @50M (G9s @50M vs G9p @50M) | 35.5 [29.07, 41.93] | negative | G9p > G9s SUCCESS |
| v2g9-12 | G9s vs G9p, latest snapshots 11-09 12:19 (G9s latest vs G9p latest) | 45.26 [42.56, 48.05] | negative | G9p > G9s SUCCESS (MUE 54.74 [51.95, 57.44]); G9s parked |
| v2g9-18 | EMA weights vs raw weights (G9p @65.97M) (G9p EMA vs G9p raw) | 51.4 [49.4, 53.4] | null | no clear gain |
| v2g4-03 | R1b-F @50M vs v1@500M (best v1) (R1b-F @50M vs v1 @500M) | 49.8 [46.9, 52.7] | null |  |
| v2g9-08 | G9s @75M vs pure gen9 search (seed 738164) (G9s @75M T 0.5 vs pure gen9 search) | 39.8 [35.3, 44.3] | negative | below 50% |
| v2g9-15 | G9p-cd vs pure gen9 search, 1000-g confirmation (new seed 738201) (G9p-cd T 0.5 vs pure gen9 search) | 43.4 [40.6, 46.2] | negative | 400-g 50.5 not confirmed |
| v2g9-21 | actor-stream long-horizon drift: G9p after +25M with actor-stream vs its start (D25 (actor-stream) vs D (start)) | 46.0 [44.0, 48.0] | negative | drift (control 49.6 +- 2.0) => actor-stream REVERTED |
| g9q-03 | G9q @112.5M vs G9p @338.6M (3x steps) (G9q @112.53M vs G9p @338.55M) | 49.4 [47.4, 51.4] | inconclusive | INCONCLUSIVE (G9q matches G9p at 1/3 the steps) |
| ns-08 | Stage 3b: pure gen9 search vs Foul Play gen9 (pure gen9 search vs Foul Play gen9) | 51.6 [48.8, 54.4] | null | Q2: H - search +4.6 +- 3.9 [+0.7, +8.5] SUCCESS |
| v2g4-05 | R1b-F @100M vs v1@500M (best v1) (R1b-F @100M vs v1 @500M) | 52.6 [49.7, 55.5] | null |  |
| v2g9-24 | G9p plateau: @265M vs @186M (G9p @265.03M vs G9p @186.08M) | 51.8 [49.8, 53.8] | inconclusive | INCONCLUSIVE |
| g9q-04 | G9r (power-law lr decay) 25M harm guard vs G9q (G9r @25M vs G9q @25M) | 49.86 [47.68, 52.17] | null | no harm => continue |
| g9q-05 | G9r-cd vs G9q-cd @50M (rule 2, decision of record) (G9r-cd @50M vs G9q-cd @50M) | 48.12 [45.04, 51.37] | null | UNDECIDED (both FUTILITY) => no gain; G9r parked |
| ns-12 | V3 I1: batched GPU leaf inference under slot contention (best: E16 B 384 vs target 35,300 leaves/s) | 7465 | negative | FAIL => V3 parked |
| v2g4-11 | gen4 search prior: R1b-F@150M vs v1@500M (prior test #1) (search + R1b-F@150M prior vs search + v1@500M prior) | 51.1 [49.1, 53.1] | inconclusive | inconclusive => keep v1 prior |
| g9q-09 | G9t (GAE lambda 0.5) 25M vs G9q (G9t @25M vs G9q @25M) | 49.9 [48.0, 51.8] | null | CONTINUE (both FUTILITY) |
| g9q-10 | G9t-cd vs G9q-cd @50M (rule 2) (G9t-cd @50M vs G9q-cd @50M) | 48.1 [46.7, 49.5] | negative | STOP: G9q-cd > G9t-cd SUCCESS (MUE 51.71 [50.25, 53.16]); G9t parked |
| ns-09 | re-freeze #1: H(G9q-cd@305, d 0.0172) vs H(G9p-cd) (H(G9q-cd@305) vs H(G9p-cd) benchmark bot) | 50.7 [47.91, 53.49] | null | NOT ADOPTED |
| g9q-16 | Milestone 1 attempt: raw G9q-cd@605M vs pure gen9 search (1000 g) (G9q-cd@605M vs pure gen9 search) | 52.5 [49.6, 55.4] | inconclusive | NOT CONFIRMED (+9.1 +- 3.9 over G9p-cd on the same pairs) |
| g9q-18 | seed variance: G9q2 (same recipe, new seed) vs G9q @25M (G9q2 @25M vs G9q @25M) | 50.2 [48.5, 51.9] | null | both FUTILITY |
| bc-15 | P4 data lever: BC-P4 (12.0M, own rating >=1900) vs BC-P3 (BC-P4 vs BC-P3) | 49.95 [47.81, 52.23] | null | B1 both FUTILITY: within ~2 points (informational) |
| g9q-19 | seed variance: G9q2 vs G9q @50M (G9q2 @50M vs G9q @50M) | 50.7 [48.5, 52.9] | null | both FUTILITY: seed variance < ~2 points |
| g9q-20 | bf16 autocast speed (A40, G9q recipe) (bf16 vs fp32) | 101.8 | null | SKIP (needs >= 1.15x): stay fp32 |
| g9q-22 | entropy schedule 0.01 -> 0.001 (G9qent), cooled vs cooled (G9qent-cd @880M vs G9q-cd @885M) | 50.64 [48.92, 52.48] | null | NO GAIN (both FUTILITY) |
| ns-16 | NNUE gate 1: 155k CPU student vs teacher and evaluate() (set H, human, K 4 dets) (student AUC 0.714 vs evaluate() AUC 0.718 / teacher 0.748) | FAIL (Bet 2 as designed stops) | negative | FAIL (Bet 2 as designed stops) |
| ns-17 | NNUE gate 1 set S (self-play, true State) (student AUC 0.796 vs evaluate() 0.773 / teacher 0.834) | c2 met, c1 not met | negative | c2 met, c1 not met |
| v2g4-12 | gen4 search prior test #2: R1b-F@300M vs v1@500M (search + R1b-F@300M prior vs search + v1@500M prior) | 51.9 [50.0, 53.8] | inconclusive | INCONCLUSIVE => keep v1@500M prior |
| v2g4-13 | R1b-F hold #1: guard trip @390.2M vs R1b-F@300M (R1b-F trip @390.2M vs R1b-F @300M) | 49.9 [47.9, 51.9] | null | CONTINUE (not clearly worse; not better) |
| ns-20 | LA2-FP Q2: paired gain of lookahead2 over the raw net vs Foul Play (lookahead2 - raw (points) vs ) | 1.3 [-2.71, 5.31] | null | NOT SHOWN |
| ns-21 | scale gate T2: lookahead2 vs deepen D1 (1,024 extra leaves) (lookahead2 (cd@805) vs deepen D1) | 49.13 [45.41, 53.21] | null | FUTILITY: 1x not shown worse than lookahead2 (naive 48.50 [45.03, 51.97]) |


## December 6 recovery audit (new evidence; older headlines retained)

| id | date | measurement | result and interpretation | source |
|---|---|---|---|---|
| g9q-35 | 2026-12-05 | R3915, cd@3915 vs cd@2030, raw T0.5, 1000 duplicate pairs | **53.18 [51.07,55.26]** [M], median-unbiased stage-wise95%; SUCCESS look10. New candidate, no automatic production/search promotion | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9q-cd3915/READING.txt`, PREREG2c748752, checkpoint e97b48fb |
| g9q-36 | 2026-12-05 | F3915, raw cd@3915 vs FP gen9 fixed200k, seed8273916 | **61.34 [58.39,64.29]** [D from raw pair scores], 494 completepairs/989 completedgames. Historical wrapper:61.3[58.4,64.2], CONFIRMED. **Fixed-n deviation:** nominal1000games not completed; no paired improvement claim versus60.8% cd@2030 | `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/conf3915/RESULTS.txt`, job1575347; independent audit below |
| c3-audit01 | 2026-12-06 | Independent audit of all planned F3915 pair IDs and valid outcomes | **INCOMPLETE_OR_INVALID** [M]:5 absentpairs495–499, singleton494,11missinggames; one no_accept. Planned1000-game score identification bounds60.6%–61.7% [D], not a confidence interval. Existing historical result is preserved with this caveat | `docs/council/sessions/2026-12-06-codex/evidence/F3915-audit.json`; `scripts/research/audit_fixed_benchmark.py` |

F3915 exact pair statistics:179won-both,248split,67lost-both; pairmean=(179+248/2)/494=61.336%. Interval=mean±1.96·sample_sd/√494. Missing-outcome bounds use606observedwins and11missingoutcomes over1000plannedgames. The unchanged deployed LA2 bot's last measured result remains ns-32; LA2(cd@3915) was not measured by this audit.

- **c3-length01** (2026-12-06): F3915 final-length split,168/330wins below25turns (**50.91%**) versus438/659 (**66.46%**) at least25turns [D from raw counts]. Incomplete nominal1000-game run; descriptive per-game groups, not a causal or paired treatment effect; different teams from dg-08. Source: `docs/council/sessions/2026-12-06-codex/evidence/F3915-length.json`.

- **k7-s0** (2026-12-06): MECHANICS-PASS,4paired mechanics replicates onA16,914.2seconds official wall [M]. Inner4,096/8,192/32,768 produced30/15/6Adamsteps and meanheldoutKL0.00638/0.00304/0.00132 [D]. Update times~41.5seconds for allarms: no measured speed benefit from larger inner batches here. Fixed-advantage surrogate is not battle return; no stronger policy or winning optimizer is claimed. Frozen source/rawmetrics: `docs/council/sessions/2026-12-06-codex/evidence/K7-metrics.json`; summary `K7-summary.json`.


## Overnight primary-verdict backfill (2026-12-06)

Recovered eight previously missing diagnostic records from primary cluster verdicts: `k0-s0`, `k1-s0-fail`, `k1-r6`, `k1-s0`, `k2-s0`, `k4-s0`, `k5-s0`, `k6-s0`. Original dates and registered verdicts retained; these are diagnostic metrics, not win-rate estimates. Exact texts/provenance: `data/backfill-primary-20261206.json`; reviewed extraction: `data/backfill-reviewed-20261206.json`. K3 remains pending primary retrieval. K1 NLL improved while ECE failed; its historical KILL stands. K0 categories are same-critic proxies and do not establish causal lost equity.

- **k8-s0** (2026-12-06, verified11:51UTC): MECHANICS-PASS,4paired mechanics replicates,outer40,960vs163,840 with inner4,096. Updates41.12vs170.57seconds;30vs120Adamsteps; meanheldoutKL~0.00630vs0.01080 [D]. Four-block local surrogate improved on matched parent-state samples, but this is not candidate return or stronger play. Raw/derived evidence: `docs/council/sessions/2026-12-06-codex/evidence/K8-*`.

- **dense-tera-s0** (2026-12-06): strict real-game all-label truth gate FAILED [M]. Over14,799actionrows,63,593eligible hidden slots were labelled; policy inputs/masks and all other wire fields were identical.71label-to-truth-feed disagreements. Same-seed diagnostic found71already in old labels,0introduced by newly filled targets. Do not infer which side of the old disagreement is wrong without further tracking analysis. Keep original failed gate and leave feature disabled in training. Raw evidence: `docs/council/sessions/2026-12-06-codex/evidence/dense-tera-*`.

- **dense-tera-s1** (2026-12-06): request-authoritative candidate passed its separately registered regression and fresh-seed parity samples [M].29,562actionrows,127,053eligiblehiddenlabels,0known-truth mismatches;71stale old targets corrected; every non-aux_tera wire field remained identical.368labels lacked usable wire truth and were excluded under the preregistered limitation. Original fill-only dense-tera-s0 FAILED remains unchanged. This is label consistency, not a playing-strength gain. Evidence: `docs/council/sessions/2026-12-06-codex/evidence/authoritative-tera-*`.

## Early-turn action proposals, 2026-12-06

**early-turn-v1-fail** [M] recorded eight forced-choice errors from the same
hidden-trapped switch. The original run failed its strict gate.

The fresh early-turn v2 pilot completed 100 original games and 4,704 full
continuations [M]. For turns 5, 10 and 15, the alternate-minus-baseline
terminal-score differences were +3.16, −0.25 and −2.08 percentage points [D].
Exploratory 95% intervals clustered by original battle were [−1.62, +7.93],
[−5.67, +5.16] and [−5.95, +1.78]. Eligible originals were 99, 99 and 96.
All three intervals include zero. The opponent was our frozen cooled incumbent.
[Protocol and evidence](../council/sessions/2026-12-06-codex/EARLY-TURN-PILOT.md).

## Turn-5 replication, 2026-12-07

**early-turn-rep-t5** completed 600 fresh originals and 28,416 continuations
across the three recorded turns [M]. The registered turn-5 alternate-minus-
baseline score difference was **−0.32 percentage points**, 95% interval
**[−2.31, +1.67]** over 600 originals [D]. The result does not establish the
direction of the effect in this matchup. The exploratory and replication
draws remain separate. Descriptive turn-10 and turn-15 intervals also
include zero. [Audit and provenance](../council/sessions/2026-12-06-codex/OVERNIGHT-20261207.md).

## External opponent, checkpoint screen and knockout forecast, 2026-12-14

**PSBot app** [M]. Raw cooled G9q 2.035B scored 50.78% (43.38 to 58.18) against
PSBot's released app with search and 48.44% (41.21 to 55.67) against the same
app without search, 64 mirror pairs each. The earlier 57.81% (51.82 to 63.81,
128 pairs, 2026-12-10) used PSBot's training runner, which chooses different
orders from the app in some positions. On the shared 64 pairs the app scored
8.59 points better than the runner (interval −2.00 to +19.19). Superiority over
released PSBot is therefore not established.
[Result](../council/sessions/2026-12-09-codex/PSBOT-SEARCH-RESULT.md)

**Uncooled live snapshots** [M]. G9q 4.920B scored 49.27% (47.28 to 51.26) and
G9P4 2.800B 48.83% (46.83 to 50.83) against cooled G9q 2.035B, 1,024 pairs each.
Neither passed the screen. Cooled and uncooled networks are not comparable, so
this is not evidence of a plateau.
[Result](../council/sessions/2026-12-06-codex/CURRENT-CHECKPOINT-SCREEN-RESULT.md)

**Knockout forecast** [M]. On 128 fresh Foul Play games the first-person threat
score ranked knockouts before a move better than HP (AUC 0.864 vs 0.733,
difference +0.131, 0.066 to 0.190). Weighting by predicted replies and Tera
added +0.050 (0.022 to 0.083). Interventions built on it have not raised
terminal score.
[Result](../council/sessions/2026-12-06-codex/FOUL-PLAY-THREAT-REPLICATION.md)

**Value of Tera** [M]. At 36 positions with a preventable knockout (768 games), the
policy scored 52.1% keeping Tera, 51.4% using it at once and 37.2% never having
it. No net gain from using it now was shown: −0.03 points over all 768 games
(−0.40 to +0.34).
[Result](../council/sessions/2026-12-06-codex/TERA-OPTION-RESULT.md)

**Compact opponent snapshots** [M]. FP16 storage changed the score by 0.00 points
(−0.51 to +0.51) over 384 pairs and cuts file size by 48%. From warm memory the
compact files loaded in a median 52 ms against 55 ms.
[Result](../council/sessions/2026-12-06-codex/SNAPSHOT-BATTLE-PARITY-RESULT.md)

**BF16 learner attention** [M]. Throughput of the full training loop rose 7.1%
on an A16 (one timed run per arm, amended workload), and learner time per update
fell 9.2%. The gain on the
A30 and A40 is unmeasured, and no live run uses it.
[Result](../council/sessions/2026-12-06-codex/ATTENTION-COLLECTOR-RESULT.md)

## Cooled 4.960B panels and the luck measurements, 2026-12-14/15

| id | date | measurement | result and interpretation | source |
|---|---|---|---|---|
| g9q-37 | 2026-12-15 | cooled 4.960B vs cooled 2.035B, raw T0.5, 2,048 mirrored pairs, seed 8264930 | **52.69 [51.27, 54.10]** [M]. Promoted to the Foul Play and PSBot lanes | `docs/council/sessions/2026-12-06-codex/CD4955-RESULT.md` |
| g9q-38 | 2026-12-15 | cooled 4.960B vs cooled 3.920B, same design, seed 8264931 | **49.80 [48.39, 51.22]** [M]. Under two points per billion decisions: G9q has plateaued in this matchup | same |
| luck-01 | 2026-12-14 | Luck ledger: 1,265 joint decisions forked 4 own × 4 opposing moves × 4 dice seeds, live G9q 4.970B | own move **5.9% [4.5, 7.7]** of a turn's value-change variance; **2.6% [1.9, 3.3]** of a GAE trace's second moment. Dice 34%, opposing move 11%, state-fixed drift 47% [M] | `docs/council/sessions/2026-12-14-codex-claude/evidence/ledger-verdict.json` |
| luck-02 | 2026-12-15 | Whole-battle luck correction with 8 parallel universes per turn, both seats' critics, 156 roots × 8 playouts | variance ratio **1.68 [1.50, 1.90]**: STOP under the registered 3× rule. About 1.9× with unlimited universes [M/D] | `.../evidence/luck/VERDICT.json` |
| luck-03 | 2026-12-15 | Does the critic's predictable one-turn drift (true state, 8 universes) predict the winner? | slope **1.06 [0.97, 1.14]** for seat one (1 = all real), Brier 0.1473 → 0.1432; reproduced independently by Codex. 64% of the drift is shared by both seats' critics; 5% of turns carry 59% of it [D] | `.../rounds/R5-claude.md`, `R5-codex.md` |
| oracle-01 | 2026-12-15 | Bound, not a bot: raw network + one exact turn from the TRUE state (16 universes, critic leaf) vs the raw network, 160 seat-swapped pairs | **71.88 [67.14, 76.61]** [M]. Changed 38% of searched decisions. Registered PRIZE: build the honest version with sampled hidden teams | `.../evidence/oracle/own.json`, `scripts/netv2_ledger/ORACLE-PREREG.md` |
| oracle-02 | 2026-12-15 | Same bound, leaf = mean of both seats' critics | **66.88 [62.05, 71.70]** [M] | `.../evidence/oracle/both.json` |
| honest-01 | 2026-12-15 | **Honest exact one-turn search**: hidden teams sampled from the player's own information, replies from its own opponent-action head, 16 worlds, vs the raw network, 160 seat-swapped pairs | **63.44 [58.62, 68.25]** [M]. PRIZE. 0.76% of forks fell back to the true team, 0.13% failed | `docs/council/sessions/2026-12-14-codex-claude/HONEST-RESULT.md` |
| honest-02 | 2026-12-15 | Decomposition arm: true hidden teams, own reply model, same teams | **65.31 [60.71, 69.91]** [M]. Bound − this = −6.56 [−12.00, −1.13] (real opponent policy); this − honest = 1.88 [−3.61, 7.36] (hidden teams) [D] | same |
| import-01 | 2026-12-15 | Honest search with every fork rebuilt from the player's own stream (importer.js), same 160 pairs | **63.44 [58.54, 68.33]** [M]; paired vs honest-01 **0.00 [−4.26, 4.26]** [D]. Fit for external play | `.../HONEST-RESULT.md` |
| distill-01 | 2026-12-15 | Honest one-turn search distilled into the raw net (40k searched decisions, β 0.02 / 0.05 / control) | primary **50.10 [48.33, 51.87]**, soft 50.30, control 50.90 [M]; OPEN by rule, null in practice; held-out CE to targets fell 0.4% then rose [D] | `.../DISTILL-RESULT.md` |
| fphonest-01 | 2026-12-15 | Honest one-turn search vs Foul Play (fixed 200k), cooled 4.960B, 504 pairs, paired with the raw network on the same teams | search **66.57 [64.08, 69.06]**, raw 61.01 [58.17, 63.85] [M]; paired **+5.56 [1.98, 9.13]** [D]: SEARCH PAYS | `.../OVERNIGHT-RESULT.md` |
| worlds-01 | 2026-12-15 | BASE / worst-case replacements / 64 worlds, 640 new pairs vs raw | BASE 59.69 [57.18, 62.20] [M]; MINREP +0.23 [−1.93, 2.40], W64 −0.62 [−3.12, 1.87] [D]: both OPEN. Search gain vs raw revised to about +9 (pooled 59.34 on 1,280 pairs) | `.../OVERNIGHT-RESULT.md` |
| noise-01 | 2026-12-15 | Reliability of the 16-world distillation labels (4,966 roots labelled twice) | r = **0.885 [0.871, 0.897]** [M]: RELIABLE | `.../OVERNIGHT-RESULT.md` |
| valuefit-01 | 2026-12-15 | Value head refit on search-game outcomes | OPEN; **not a test**: the fit kept epoch 0, so the arm was the original network [M] | `.../OVERNIGHT-RESULT.md` |
| valuefit-02 | 2026-12-15 | VALUEFIT2: critics trained on 10,000 pairs of search games; share of 20,762 searched decisions they change | head 1.88%, full copy 1.81% [M], 5% required: **STOPPED**, no match. Held-out log loss gain 0.0038 [0.0015, 0.0064], of which 0.0033 is recalibration [M] | `.../VF2-RESULT.md` |
| search-gain-01 | 2026-12-15 | Honest one-turn search vs the raw network, live 4.970B (8e110c66, not the cooled deployment net), the 10,000 pairs of VALUEFIT2's training data (descriptive) | **58.34 [57.72, 58.97]** [M]; raw vs raw 49.91 [49.28, 50.54] | `.../VF2-RESULT.md` |
| pkmnbot-00 | 2026-12-15 | First rated games on pkmn.bot, Gen 9 random battles, cooled 4.960B + search, until 20:25Z | 16 wins, 22 losses, rating 1494 ± 58 (provisional) [M]. Foul Play is rated 1417 ± 35 there, the top bot 1633 ± 23 | `scripts/pkmnbot/` |
| itemfix-01 | 2026-12-15 | Telling the network that an opponent's item is gone (zero-shot input change), 10,000 pairs, raw network on both sides | **50.58 [49.95, 51.20]** [M]: not adopted (bar: interval above 50); candidate for the next training run | `scripts/netv2_itemfix/RESULT.md` |
| pikanode-01 | 2026-12-15 | Sampled worlds in the Rust simulator pikapro against Showdown, random play to the end | 964 of 964 loaded worlds identical in every message, request, network input and winner [M]; about 5 times faster per choice including our trackers (669 vs 120 us) [M] | `rust/pikanode/README.md` |
| deep-screen-01 | 2026-12-16 | Playout search: both sides played by the network for 1, 4 or 8 turns in 64 sampled worlds; 640 pairs per arm vs raw | one-turn search 56.25; 1 turn 61.09, 4 turns 65.78, with replacements 66.33, **8 turns 66.56 [64.15, 68.97]** [M]; 8 turns minus one-turn search **+10.31 [7.39, 13.23]** [D]. A screen: the opponent is the network that the search predicts with; confirmation and Foul Play running | `docs/council/sessions/2026-12-16-deep/DEEP-RESULT.md` |
| deep-confirm-01 | 2026-12-16 | Confirmation of the 8-turn playout search (Rust simulator) on 1,000 new seat-swapped pairs per arm vs raw | one-turn search 57.90 [55.93, 59.87], 8 turns **64.85 [62.92, 66.78]** [M]; paired **+6.95 [4.57, 9.33]** [D]: adopted under the registered rule (screen: +10.31). The opponent is the network that the search predicts with; Foul Play running | `docs/council/sessions/2026-12-16-deep/DEEP-RESULT.md` |
| terminal-pilot-01 | 2026-12-16 | Pilot: which playout depth picks the truly better move; 2,473 decisions of 1,000 raw games, 128 worlds, truth from 128 true battles per move | against one-turn search, points per game: 4 turns +9.4, 6 turns +11.4, 8 turns +10.8, 16 turns +11.3, to the end +8.6 [3.3, 14.0]; best move by the truth +38.1 [32.4, 44.2] [M]. No sign that depth beyond 6-8 turns helps; stage 2 not run (reason in the report) | `docs/council/sessions/2026-12-16-deep/TERMINAL-PILOT.md` |
| fpdeep-01 | 2026-12-16 | 8-turn playout search against Foul Play (200k iterations) on the teams of the one-turn and raw arms | 64.79 [61.75, 67.84] on 436 of 504 pairs [M]: below the registered minimum, **no verdict**; minus one-turn search **-1.15 [-4.92, 2.63]**, minus raw +3.56 [-0.46, 7.57] [D]. The +6.95 against our own network does not show here; not put online | `docs/council/sessions/2026-12-16-deep/DEEP-RESULT.md` |
| replies-01 | 2026-12-16 | How well the simulated opponent of our search predicts real orders: 11,091 orders of arena bots in 399 games; controls on our own games | share of real orders with probability below 2%: control (assumption true) 2%, arena **15%** [M]; log loss 1.44 as now, 1.31 our network at temperature 1, 1.23 human-trained network, **1.14 half of each** [M]; same order for each of six bots. Updating the weights during a battle makes it worse (+0.05) [M] | `scripts/netv2_ledger/PERSONA-PREREG.md`, `replies.py`, `replies_mix.py` |
| persona-01 | 2026-12-16 | Who plays the simulated opponent in the 8-turn search; 1,000 pairs per arm against a human-trained network with its own search | own network at 0.5: 60.05; at 1: 60.80; **half own, half human-trained: 62.70 [60.78, 64.62]** [M]; mixture minus own at 0.5 **+2.65 [0.51, 4.79]**, 97.5% [0.20, 5.10] [D]: PASS, narrowly | `docs/council/sessions/2026-12-16-deep/PERSONA-RESULT.md` |
| fpmix-01 | 2026-12-16 | The mixed-opponent search against Foul Play (200k iterations), 504 pairs on the teams of the earlier arms | **66.57 [63.71, 69.43]** [M]; minus one-turn search **+0.00 [-3.74, 3.74]**, minus raw +5.56 [1.76, 9.35] [D]. No sign of a gain over the live search; randomised live trial instead of a switch | `docs/council/sessions/2026-12-16-deep/PERSONA-RESULT.md` |
| belief-01 | 2026-12-16 | Ceiling of better knowledge of the opponent's sets in the 8-turn search; 2,473 decisions with stored truth | real sets of seen Pokemon **+3.63 [0.76, 6.48]** points per game, all real sets +17.00 [13.03, 21.16], true value of every move +28.95 [23.87, 34.31] [M]. Rule: build inference of the seen sets | `docs/council/sessions/2026-12-16-deep/PERSONA-RESULT.md` |
| distill2-01 | 2026-12-16 | Fine-tuning the network toward the 4-turn playout search; 210,637 positions, 4 recipes; student against parent, both raw, 2,000 pairs | **49.60 [48.35, 50.85]** [M]: DEAD by the rule. Share of the possible gain: 43.5% on training positions, 3.2% on held-out ones [M] (post-hoc control): it memorises and does not generalise | `docs/council/sessions/2026-12-16-deep/DISTILL2-RESULT.md` |
| evidence-01 | 2026-12-16 | Do an opponent's past choices reveal its hidden sets? Drawn teams weighted by the likelihood of its orders (no training); 1,087 held-out arena games, scored once | next order **+1.85% [1.45, 2.26]** log loss, later revealed moves **+6.53% [3.88, 8.85]**; control with known sets: every candidate move +10.75% [7.60, 14.14] [M]. GO by the rule; worth in games not shown | `docs/council/sessions/2026-12-16-deep/EVIDENCE-RESULT.md` |
| lead-test-01 | 2026-12-16 | Is a narrow lead in the search noise? 2,473 stored decisions with independent true values | asking for a lead of one standard error: **-2.77 [-5.04, -0.60]** points per 100 games [M]: closed | `docs/council/sessions/2026-12-16-deep/EVIDENCE-RESULT.md` |
| bench-01 | 2026-12-16 | Are the teams drawn by the search possible? 1,500 generated teams, 1 to 5 seen | 22-37% broke the generator's rules; 0.0-0.3% when the generator itself completes the team [M] | `docs/council/sessions/2026-12-16-deep/EVIDENCE-RESULT.md` |
| beliefs-01 | 2026-12-16 | The raw network told the real sets of the seen opposing Pokemon, no retraining; 2,473 stored decisions with true move values | **+2.10 [-0.10, +4.40]** points per 100 games [M]: OPEN by the rule; +1.89 [-1.21, +5.15] on clean decisions, scaled (post hoc) | `docs/council/sessions/2026-12-16-deep/BELIEFS-RESULT.md` |
| beliefs-02 | 2026-12-17 | The raw network given hidden-move chances weighed by the opponent's past orders, no retraining; same 2,473 decisions | **+0.24 [-0.74, +1.25]** points per 100 games [M]: OPEN by the rule (closed below +1); against the same weights shuffled -0.04 [-1.10, +1.06]; true moves +0.17 [-1.59, +1.95] | `docs/council/sessions/2026-12-16-deep/BELIEFS-RESULT.md` |
| style-01 | 2026-12-17 | Does an opponent have a style (tilt over 15 kinds of orders) that shows within a game? 586 later arena games, fitted on other bot families | next order predicted **+1.45% [1.09, 1.83]** better [M], of which learning in the game +0.76% [0.47, 1.08]: KILL (bar +2%) | `docs/council/sessions/2026-12-16-deep/STYLE-RESULT.md` |
| transfer-01 | 2026-12-17 | Does late self-play help against players outside the family? G9q cooled at 0.6, 2.0, 5.0B against a human clone, a scratch net and a sister run; 135,168 mirrored pairs | from 2.0 to 5.0B: +22.4 Elo [18.4, 26.4] against itself, +8.7 [2.2, 15.2] P4, +16.2 [9.9, 22.6] G9s, +17.6 [12.2, 23.2] G9P4 [M]; registered verdict OPEN (no opponent passed the sensitivity check) | `docs/council/sessions/2026-12-16-deep/TRANSFER-RESULT.md` |
| depth-01 | 2026-12-17 | Do 8 layers let the network judge better than 4? 20.48M self-play positions learnt once, scored on 20,000 new games | who wins, thousandths of a nat: 8 over 4 **-0.17 [-0.43, +0.09]** late, -0.16 [-0.98, +0.62] from nothing; scale +4.49 [3.72, 5.28] [M]: NOT DEPTH, no fork | `docs/council/sessions/2026-12-16-deep/DEPTH-RESULT.md` |
| free-01 | 2026-12-17 | Playout search over every legal move, the network's prior ignored, against the same search with a 1% cut; 1,000 pairs against P3 with a 4-turn search | 67.45 against 62.70, **+4.75 [2.03, 7.47]** points [M]: PASS; includes 15.1 decisions a game that the 1% cut does not search at all; Foul Play next | `docs/council/sessions/2026-12-16-deep/FREE-RESULT.md` |
| informed-01 | 2026-12-17 | Playout search with legal hidden teams (EXACT), and weighed by the opponent's past orders too (INFORMED), against the same search with random hidden teams; 1,000 pairs each against P3 with a 4-turn search | EXACT -1.95 [-4.25, 0.35], INFORMED **-2.95 [-5.41, -0.49]** points (97.5%) [M]: past choices closed for the search | `docs/council/sessions/2026-12-16-deep/INFORMED-RESULT.md` |
| blind-01 | 2026-12-18 | Are the moves our network dismisses (prior < 1%) really better? 2,972 positions from 999 recorded arena games; FREE's pick judged by an independent second run of playouts, and played to the end without the critic | blind picks (30.6% of positions): second run **+1.97 [1.67, 2.29]**, to the end **+1.86 [1.35, 2.35]** hundredths of a win over MIX's move [M]: REAL, training fork designed next | `docs/council/sessions/2026-12-16-deep/BLIND-RESULT.md` |
| bench-02 | 2026-12-16 | Levels and used moves of the arena against our sets file, 1,850 recorded games | 0.6% of Pokemon with another level, 0.4% of used moves outside our pool [M] | `docs/council/sessions/2026-12-16-deep/BELIEFS-RESULT.md` |
| fpfree-01 | 2026-12-18 | The search over all legal moves (FREE) against Foul Play (200k iterations), 504 pairs on the teams of fpmix-01 | **No verdict: run not fit** [M]. 375 of 34,349 decisions crashed (fpmix-01: 0 of 36,602) and played a random move; 26 games lost on the clock and 1 given up (fpmix-01: 0). For the record only: 63.49, minus fpmix-01 -3.08 [-7.17, +1.02] [D] | `scripts/netv2_ledger/FREE-PREREG.md` |
| formes-01 | 2026-12-18 | Do the worlds our search rebuilds from the battle log have the right formes and Slow Start counts? 60 games per run with teams that hold the affected Pokemon (not a usual sample) | before the repair **183 of 1,058** active formes and **93 of 164** Slow Start counts wrong; permanent formes were wrong too (not counted) [M]. After it, a wider check in four runs: 57 of 164,845 comparisons wrong, all a missing "shiny" [M]. All earlier search results, and the live bot, were made with the fault; its worth in games is not measured | `docs/council/sessions/2026-12-16-deep/audits/R65-fpfree2.md` |
| rare-labels-01 | 2026-12-18 | Are some of the moves our network dismisses (prior < 1%) better in self-play positions, and can they be told apart? 217,531 positions, paired playouts to the end | on average **-3.49 +- 0.10** points per 100 games against the network's move; picked by the critic **+5.27 +- 1.04** better than picked at random (1,500 positions) [M]. Post hoc: a third of the variance is signal; where the critic leads by over 0.15, +4.02 +- 0.69 (6,280) [M]. Whether training on them helps is not yet known | `docs/council/sessions/2026-12-16-deep/RARE-LABELS.md` |
| fpreplay-01 | 2026-12-19 | Foul Play replay after the importer, clock and formes repairs, 200k iterations, 504 pairs an arm on fresh teams: MIX and FREE | MIX **71.03 +- 2.65**; FREE 3.77 points below it [M]. MIX stays | `docs/council/sessions/2026-12-16-deep/FREE-RESULT.md` |
| again-01 | 2026-12-19 | Does searching our next simulated move change the pick for the better? 1,243 recorded arena games | +0.036 [-0.032, +0.095] hundredths of a win a decision [M]: DROP by the rule (upper end below +0.27) | `docs/council/sessions/2026-12-16-deep/AGAIN-RESULT.md` |
| trial-01 | 2026-12-19 | Live on pkmn.bot: 8-turn search (DEEP) against one-turn search (ONE), drawn at random for each battle | DEEP - ONE **+3.56 +- 4.52** points [M], stopped by the user's decision at 1,736 of 3,000 battles: no verdict | `scripts/pkmnbot/TRIAL-PREREG.md` |
| ktune-01 | 2026-12-19 | How many playout pairs should a rare-move lesson have? Cost measured, learning curves, then 16 pairs against 8 at equal cost on 161,588 positions | model: 14 to 15 [11, 21], registered OPEN; direct: share of the true variance +0.11 [-0.19, +0.41], top 5% +0.11 [-0.45, +0.60] [M]: no equal-cost advantage detected | `scripts/netv2_rare/RARE-LABELS.md` |
| cause-01 | 2026-12-19 | Where is the signal of the rare-move lessons lost? The search's favourite dismissed moves (top tenth, 4,343 positions) played to the end against three opponents | against our own network +0.95 [0.19, 1.60], human-trained P4 **-2.93 [-3.57, -2.33]**, from-scratch G9s **-2.42 [-3.16, -1.72]** points against the network's own move [M]: they are good mainly against ourselves. Rebuilt independently by Codex | `scripts/netv2_rare/RARE-LABELS.md` |
| cause-02 | 2026-12-19 | The same question as a learning test: is a low-noise search score for every dismissed move a better lesson? | picks of the network's head +0.15 [-0.46, +0.96], of the search itself on the same games +3.37 [2.33, 4.47] [M]: the registered foresight rule holds, the network does not see from the position what playing on shows (last block and new head trained only, about 160,000 positions) | `scripts/netv2_rare/RARE-LABELS.md` |
| equal-01 | 2026-12-19 | Mixed simulated opponents against our network alone, 8 sampled worlds each, judged on the opponent left out; same positions as cause-01 | +0.19 [0.07, 0.31] on G9s, +0.18 [0.07, 0.28] on P4, a decision [M], **exploratory**; a test on new games is registered in `scripts/netv2_third/PREREG.md` | `scripts/netv2_rare/RARE-LABELS.md` |
| arena-01 | 2026-12-19 | Where are arena games lost? The value's promise minus the result, 3,224 arena games against 2,793 games with a copy of ourselves | 10.9 points a game too optimistic on the arena, 5.0 against the copy; the rest comes after turn 8, most visibly when the opponent uses Tera (-4.5 against -0.9) [M], **exploratory** | `scripts/netv2_arena/WHERE-RESULT.md` |
| reader-01 | 2026-12-20 | Does a small trained model that reads the imagined games choose better than a threshold on their average, against an opponent it has not seen? 16,383 decisions of cause-01 | ridge minus threshold +0.11 [-0.00, +0.22] on G9s, -0.00 [-0.09, +0.08] on P4, +0.07 [-0.04, +0.20] on S, points a decision [M], **exploratory**: too small to build on | `scripts/netv2_reader/RESULT.md` |
| loop-duel-01 | 2026-12-20 | Would a looped transformer (one shared step a turn) help, and how much? Proofs and calculations on the 16,383 stored decisions of cause-01; Claude subagent against Codex, three rounds; nothing trained | Not worth building: forecast raw +0.64 [-0.36, 1.97], live search +0.05 [-0.61, 0.73], lead over the same lessons without a loop about 0 [E]. After turn 1 a loop can add only the critic's drift, variance 17.9 points² at turn 4 against about 60 for turn 1 [M, exploratory]. Perfect foresight of rare moves is worth about 0.34 / 0.71 / 0.95 points a decision at 1 / 4 / 12 turns [D]; the first table (0.74 to 1.23, normal formula) was wrong and is withdrawn | `docs/duels/2026-12-20-turn-loop/VERDICT.md` |
| rare-01 | 2026-12-20 | Does training on lessons about moves the network dismisses (prior < 1%) make it stronger against a network it never met? Two 64M forks of G9q from 5.385B, with and without lessons, 20,000 pairs each against P4 | with 75.52, without 73.17: **+2.35 [+1.79, +2.91]** [M], PASS by the rule; against P3 +3.69 [+2.44, +4.93], 4,000 pairs, diagnostic [M]. One run per arm, and held-out lessons are not learnt (agreement 0.00 to 0.04), so training luck is not excluded; check running (`scripts/netv2_rare/DRIFT-PREREG.md`) | `docs/council/sessions/2026-12-16-deep/RARE-RESULT.md` |
| drift-01 | 2026-12-20 | How far do two blind continuations of the main gen 9 run from the same checkpoint (5.385B) drift apart in about 64M decisions? 40,000 pairs against each other | main run's snapshot 50.63 [50.31, 50.95] against the rare-move fork's control arm [M]. Runs that differ only in luck and setup details can differ by more than 0.5 points; the bar of SIGHT's decision rises to 50.63 as registered | `scripts/netv2_sight/PREREG.md` |
| drift-02 | 2026-12-20 | Is the gain of rare-01 larger than the luck of a training run? Six snapshots of the blind main run (5.385B to 5.465B) and the control arm on the same 20,000 pairs against P4 | blind mean 73.48, sd 0.47 (72.72 to 73.98); with lessons 75.52, **+2.04** over the mean, bound 74.70: **STANDS** [M]. Direct play against the control arm 52.56 [52.11, 53.01] [M]. One training run with lessons; six of the seven blind networks share one run | `scripts/netv2_rare/DRIFT-PREREG.md` |
| rare-02 | 2026-12-22 | Does the gain of rare-01 come back when the training with lessons is repeated with another seed (9121802, A16)? The primary test's 20,000 pairs against P4 | **75.47 ± 0.40**, +1.99 over the blind mean 73.48, bound 74.70: **REPEATED** [M]. Second minus first run −0.04 ± 0.56, directly against the first 50.24 ± 0.45 [M]; 0 void of 40,000. Raw networks only; the search test decides what goes online | `docs/council/sessions/2026-12-16-deep/RARE-RESULT.md` |
| rare-search-01 | 2026-12-23 | Does the gain of rare-01/02 survive with the live bot's search, and is that network better than the live one? 4,000 duplicate pairs an arm against P3 and J, both searching; two questions at 97.5% | rare - blind **+0.11 [-1.43, +1.66]**, rare - live **+0.46 [-1.08, +2.01]** [M]: OPEN on both, the live network stays. The raw +2 (against P4) lies outside the first interval | `scripts/netv2_rare/SEARCH-RESULT.md` |
| arena-best-01 | 2026-12-23 | Does the repaired 8-turn search (MIX) win more on pkmn.bot than our earlier versions did, against the same opponents? One look at 1,500 battles, fixed on 2026-12-19 | now - before **+1.36 ± 3.66** points within opponents [M]: no difference shown. Record 540 of 1,501 (36.0%): awsome-battler v2 33.3% of 681, MissingNoZero P4S4 34.5% of 565, MissingNoZero P5 46.1% of 141, AWRorus RBPolicyV3 47.1% of 68. Not randomised: other bots may have changed as well | `scripts/pkmnbot/since.py` |
| sight-hidden-01 | 2026-12-20 | Does the sighted network of November (P1, 30M + 5M decisions) use its own Tera types? It plays itself with those inputs blanked; 40,000 pairs | 52.35 [52.04, 52.66] for the one that sees them [M]. Diagnostic: the input is used, but a network trained with it may also suffer from its absence, so this is not the gain from sight | `scripts/netv2_sight/PREREG.md` |
| third-01 | 2026-12-20 | Does a third, different simulated opponent (G9s) make the live search (our network and P4) choose better at equal computing, against a strong network it does not simulate? 25,000 new games, 21,010 scored decisions, picks played to the end | +0.056 [-0.017, +0.129] points per 100 games a searched decision [M]: **OPEN** by the rule. Two opponents against our network alone: -0.020 [-0.102, +0.062] [M], no verdict. The +0.19 and +0.18 of equal-01 did not show up at that size | `scripts/netv2_third/RESULT.md` |
| mix-01 | 2026-12-20 | Who does the gen 9 learner really play against? Logged mix over 1,539 updates of rare-01's control arm, and the sampler's code; found by Codex, checked by Claude | games: itself 49.1%, frozen pool 34.1%, other snapshots 12.7%, scripted bots 4.1% [M]. The frozen pool is 14 files drawn evenly, 13 of them old bests of the same run, so the human-trained P3 plays about **2.4%** of games [D] and the run's own line about 94% [D]. The flag `--p-frozen 0.67` hides this | `docs/thesis/results.md` (this row) |
| sight-look1-01 | 2026-12-20 | Is seeing its own Tera types clearly useless to an already trained gen 9 network after 64M more decisions? Sighted copy against the blind control arm from the same start, raw networks, 40,000 pairs | 51.46 [51.14, 51.78] for the sighted one, 0 voids [M]: not futile, so training **continues** to +300M as registered. Not a success: this look can only stop the test, and the blind opponent was the weaker of two blind networks (drift-01: 50.63) | `scripts/netv2_sight/PREREG.md` |
| sight-look2-01 | 2026-12-23 | Is a gen 9 network that sees its own Tera types stronger than its blind twin after 300M more decisions? Both cooled, raw networks, 40,000 pairs a contrast | directly **52.07 [51.75, 52.39]** (needed: lower end above 50.63); against G9P4, paired, **+1.89 [+1.44, +2.33]** [M]: **PASS**. One training run; raw only, the test with search comes before going online | `scripts/netv2_sight/RESULT.md` |
