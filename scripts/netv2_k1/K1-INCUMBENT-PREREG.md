# K1 incumbent audit (r6) — does the played reply depend on our hidden bench?

Pre-registered 2026-11-29 before any of the statistics below were computed.
Council session 2026-11-28-kimi, item K1, incumbent half only. No repaired search is built. A PASS does not start Stage 1 and does not change a bot.

## Why this replaces r1–r4
- `runs/k1-incumbent` (8281201) FAILED: uppercase ids + immutable `pokemon[i]=x` → `n_private=0`.
- `runs/k1-incumbent-r2-bad-align` (8281202): independent per-side world drops mis-paired `y_k`. Quarantined.
- r3 (8281203): matched expand but double leaf-score + `combine` re-drop risk. Cancelled in review.
- r4 (8281204): matched single-pass solve, but `_mon_from_set` wrote the **library** species id (`set_species` base) onto the engine mon. Cosmetic/battle formes (`mimikyubusted`, `palafinhero`, `sawsbuckautumn`, …) became the base id, so MCTS `switch <newid>` no longer matched `convert.switch_ids` (`action` → None) and PREREG “species stay” was violated (~2% of mutable slots in a 200-record probe). Never launched as official after review.

r5 (`runs/k1-incumbent-r5`, seed `8281205`) completed: PASS, TV>0.05 on 296/400 and flips on 189/400, with every row keeping 8 worlds. It did not enforce one copy of each record id. The same battle is in both shards, so 33 ids were scored 3 or 4 times (400 decisions from 174 records). That run is unchanged and is not the r6 sample.

This file locks r6. Output: `runs/k1-incumbent-r6`. Seed `8281206`. A record id already seen is skipped, so each battle contributes at most two scored decisions.

## Question
On logged gen9 positions, with the cd@2030 network as the leaf, does `lookahead2`'s one-ply equilibrium move when our **unrevealed bench sets** change and the opponent's determinization stays fixed?

Scope: only non-active, non-fainted bench slots. Active moves/item/ability/Tera are not permuted. `LeafEncoder` keeps own-side species/move ids/ability/item/stats from the root battle observation and only patches HP/status/PP/flags from the engine — so this audit measures dependence through **engine one-ply physics** (and HP/status leaf patches). Partial test of the full clairvoyance claim.

## Data
Checkpoint `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9q-cd2030/final/02035041391.pt`, md5 `55940b3f79245514c8444bf57972487c`.

Positions: `part-00006.jsonl.gz` and `part-00007.jsonl.gz` under searchlabels gen9randombattle, source contains `6771931`. Up to two decisions per record via `netsearch_study.targets` with seed `8281206`, stop at 400 scored decisions. A record id already seen in either shard is skipped, whether or not that copy scored. Need ≥2 legal actions.

Scored only if ≥1 bench mon has a library set differing in fingerprint (moves as a set, ability, item, tera; case-normalised; `unknownitem`/`none` empty). Single-set species skipped. No mutable bench → skip, not TV=0.

## Procedure
8 worlds, production `world_matrix` + `solve_bayes` (1000 iters), min_prob 0, cd@2030 leaves. Counterfactuals reuse the same eight converted worlds. Per mutable slot, each counterfactual draws one different library set (`posterior` on `set_species(norm(id))`; weights = set counts `s.n`; seed `8281206` mixed with position id and counterfactual index). Replaces moves, ability, item, EVs/IVs (rebuilt stats), Tera. **Species/forme id, level, HP fraction, status, and weight stay.** A move the engine mon already has keeps that move's current PP; a new move is PP 16 and not disabled (bench is not choice-locked). `make_mon` uses `norm(engine id)` for the Pokemon id (not the library base key). Active stays. Opponent stays. Rebuild `pe.Side`/`pe.State` only for replaced slots; base path does not rebuild. Unchanged `state_str` after non-empty plan → error. Fresh Pokemon objects per world.

**Matched worlds.** Expand all eight base and eight alt, holes for failures. Keep indices that expand and build a matrix on both sides. `solve_bayes` on that matched list (same row-intersect as `combine`). <2 matched → error. One leaf pass per side before matrix build. An obs/n_leaves mismatch aborts that decision; it is not a dropped world.

## Statistics
Per counterfactual: mean over matched worlds of name-aligned `0.5 * L1` on opponent mixtures (differing option sets → 1). Position TV = mean of 8 counterfactuals. Root flips if any counterfactual’s `argmax` action index differs from the matched-set base.

Smoke: 1 decision, `n_private >= 1`, `n_matched >= 2`, zero errors. Not used in the decision.

## Decision
`FAILED` if errors >20% of attempts, or <400 scored, or <100 with `n_private > 0`.

Else `PASS` iff TV>0.05 on ≥5% and root flips on ≥3%; else `KILL`.

PASS does not authorise repaired search, benchmark, or training.

## Code
`scripts/netv2_k1/decide.py` md5 `84934a00816ac594b7ac45bdb2fd444c`. `scripts/netv2_k1/k1_audit.py` md5 `01ec119219ec1ec94306f28ce56089aa`. Driver refuses mismatched md5s. Official runs refuse a CUDA device named A30 or A40.

## What this does not do
Does not modify `lookahead2`. Does not train. Does not touch A30/A40. Does not reuse r1–r4 outputs as a verdict.
