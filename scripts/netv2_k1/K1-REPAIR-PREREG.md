# K1 repair Stage 0 — invariance of the information-set reply, and the opponent-facing posterior

Pre-registered 2026-11-30 before any of the statistics below were computed.
Council session 2026-11-28-kimi, item K1, the two Stage 0 gates that r6 did not measure.
r6 (`runs/k1-incumbent-r6`, seed 8281206) is unchanged: PASS, TV>0.05 on 284/400, root flips on 185/400, one copy of each record id. That is the incumbent half (portfolio gates i and iv). This file locks the repair half. It does not modify `lookahead2.py`. A PASS does not start Stage 1, a benchmark, or training, and it does not change a bot.

## Population
`part-00006.jsonl.gz` and `part-00007.jsonl.gz` under searchlabels gen9randombattle, source contains `6771931`. The two shards contain the same 366 battle ids (732 rows). A record id already seen is skipped. Checkpoint `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9q-cd2030/final/02035041391.pt`, md5 `55940b3f79245514c8444bf57972487c`. Gen4 is a later replication, after this gen9 lock, and is not part of this run.

## Repaired reply
On one logged decision the repaired opponent reply is the Monte Carlo form of `π_o(b | I_o) = Σ_z q(z | I_o) π_o(b | I_o, z)`.

- `I_o` is the public information for our side. The searchlabel stream has no `|poke|` lines. Species, level, and team order are the request side's `details` and order, the same fields `|poke|` would have carried. Moves come from `|move|` (not `[from]`), the first `|-ability|`, `|-terastallize|`, and `inference.evidence` item / choice / leftovers / life-orb constraints. The request's moves, ability, item, tera, EVs, and IVs are not read.
- `q` is `inference.consistent` plus the same lead weights as `inference.posterior` (`n_lead + 0.01 n` on the lead, otherwise `n - n_lead + 0.01 n`). Revealed moves, ability, item, and tera are hard constraints. Speed races and damage ranges are not used: those need the observer's private stats.
- One decision draws `Z = 4` team hypotheses with seed `8281207` mixed with the decision id. The same four hypotheses are paired with every opponent world. They are not redrawn per world and they are not redrawn per private-bench permutation.
- Opponent worlds: `K = 8` draws from `search.convert`, seed mixed as `:opp`. Their side stays. Our side is rebuilt. Every Pokémon, including a fainted one, takes the hypothesis set: forme id, level, HP fraction, status, and weight stay; moves, ability, item, tera, and EVs/IVs come from the set. A fainted Pokémon stays at 0 HP, and its max HP is the hypothesis HP stat, because the leaf uses that max HP as a feature. Every belief move has PP 16 and is not disabled. The censored leaf's own max PP for those moves is 16, so the PP fraction is 1. The side last-used-move index is copied from the engine side and is not remapped.
- `π_o(b | I_o, z)` is production `solve_bayes` (1000 iterations, `min_prob` 0) on the one-ply matrices of those belief worlds. Rows are the belief team's engine options (`legal` is all ones, `move_ids` are the active hypothesis moves), not the true request mask. The reported reply is the equal average of the four `y_{k,z}`, name-aligned, missing names contributing 0.
- Belief leaves use a copy of the root observation whose own-slot `moves`, `move_p`, `move_type`, `move_num`, `item`, `item_p`, `ability`, `ability_p`, `tera`, `tera_p`, `stats`, and the flags `item_known`, `item_none`, `ability_known`, `n_moves_known` are overwritten from that hypothesis. Species stays the public species. `LeafEncoder` then patches HP, status, PP, and volatiles from the belief engine state. The true request's move, item, ability, tera, and stat ids are not the features the reply is scored on.
- Wish, substitute HP, and trapping are not copied from the request. A pending wish heals the hypothesis active max HP // 2. Substitute HP that is still up is the true remaining HP times hypothesis max HP / true max HP, and at least 1. `force_trapped` is false when the hypothesis holds Shed Shell or is Ghost. Otherwise it is true when the active mon's public volatiles include `trapped`, Ingrain, Octolock, or No Retreat, or when this opponent world's ability traps the hypothesis: Shadow Tag unless the hypothesis also has it, Magnet Pull if the hypothesis is Steel, Arena Trap if the hypothesis is grounded. Grounded means not Flying, not Levitate, and not Air Balloon, unless the item is Iron Ball. A terastallized mon uses its tera type for that check. The leaf `trapped` bit is this flag and `maybe_trapped` is 0. The request's `trapped` and `maybeTrapped` flags are not inputs.
- A hypothesis is persisted for the whole one-ply expansion, including the forced-switch continuation inside that belief world. There is no second draw after the candidate action.
- Leaf values are computed once per distinct `(belief state_str, censored-observation token)` and reused. Production `lookahead2.py` is not edited.

## Gate A — invariance (seed 8281207)
Same bench permutation as r6: non-active, non-fainted slots whose library fingerprint differs, species and HP fraction and status stay, eight permutations, stop at 400 scored decisions, at most two decisions per battle. A decision is scored only when at least one bench slot is mutable. Common random numbers: the opponent draws and the belief draws do not depend on the permuted bench.

The bench permutation is r6's replacement: moves, ability, item, tera, and the set's stats change, the replacement stores `terastallized` as false, and it re-rounds HP through the new max HP. The repaired reply does not read HP, max HP, or that flag from the replacement. Forme id, level, HP, max HP, status, weight, sleep, and the terastallized flag are taken from the mon before the permutation.

For each permutation, recompute the repaired reply. Replies are compared by opponent-world index, not by the order of worlds that happened to survive. The decision's `max_tv` is the maximum name-aligned total variation (`decide.pair_tv`) over those indices. A permutation whose set of usable world indices differs from the base, including one with fewer than 2 usable worlds, has TV 1 and the decision is still scored. Fewer than 2 usable worlds on the base is a harness error. A difference in any world's belief `state_str` or censored-observation token has TV 1. Option sets that make `pair_tv` return 1 have TV 1.

`FAILED` if errors exceed 20% of attempts, or fewer than 400 decisions are scored, or fewer than 100 scored decisions have a mutable bench.
Otherwise `PASS` iff every scored decision has `max_tv <= 1e-6`. Any decision above `1e-6` is `KILL`.

## Gate B — posterior (seed 8281208)
CPU only. No leaf network. Up to six decisions per battle, stop at 2000 decisions with at least two legal actions. The file has 366 battles, so these 2000 decisions are repeated measures from that population, not 2000 battles. No parameter is fit. Labels are the request's moves, ability, item, and tera.

A mon is scored when the library's oracle (conditioned on the true moves, ability, item, and tera) puts positive mass on the true fingerprint, and the public log has revealed at least one of move, ability, item, or tera. Fingerprints are order-insensitive and case-normalised; empty item includes `none` and `unknownitem`. `q` uses the public reveals. The static posterior uses species only (no lead flag, no evidence, no reveals). `nll = -log(max(p, 1e-12))` with `p` the mass on the true fingerprint. The reported NLL is the micro-average over scored mons.

ECE uses ten equal-width bins on the probability of the modal fingerprint versus whether that fingerprint is the truth. Bin index is `min(9, int(confidence * 10))`.

`FAILED` if errors exceed 20% of attempts, or fewer than 2000 decisions are scored, or fewer than 1000 mons are scored, or the static NLL is not finite.
If the static NLL is 0, the NLL comparison passes iff the q NLL is 0. Otherwise it passes iff `(nll_q - nll_static) / nll_static <= 0.01`.
ECE passes iff `ece_q <= 0.02`.
Gate B `PASS`es iff both pass; otherwise `KILL`.
The three inequalities allow `1e-12` absolute slack on `0.01` and `0.02`, and `1e-15` on `1e-6`, so a value that is the boundary in decimal and one binary ulp over it still passes.

## Joint decision
`FAILED` if either gate is `FAILED`. `KILL` if either gate is `KILL`. `PASS` only if both are `PASS`.
Output: `runs/k1-repair-s0`. Smoke (1 decision, 1 permutation, 2 worlds, 2 beliefs, 1 posterior decision) is a pipeline check and is not an input to the decision. Smoke must score at least one posterior mon and return invariance `max_tv <= 1e-6` with zero belief-state differences.
Official runs refuse a CUDA device whose name matches `\bA[34]0\b`. Overlap is the data-host A16 only.

## Code
`scripts/netv2_k1/repair_decide.py`, `k1_public.py`, `k1_repair.py`. The driver also pins `k1_audit.py` md5 `01ec119219ec1ec94306f28ce56089aa` and `decide.py` md5 `84934a00816ac594b7ac45bdb2fd444c` because the repair calls their world-matching helpers. Those two files are not the repair.

## Out of scope
No change to the production player. No Stage 1 games. No training. No A30 and no A40. No use of r6's rows as this run's sample. Belief move PP is 16 for every move, including a fainted Pokémon. Gen4 is not in this run.
