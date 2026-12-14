Round 4. Read docs/council/sessions/2026-12-14-codex-claude/: DOSSIER.md, rounds/R3-codex.md (yours), rounds/R4-claude.md (Claude's new proposal), and
scripts/netv2_ledger/{LUCK-PREREG.md,luck.py,luck_analyse.py,host.js}. Useful code: src/porygon/v2/train.py, workers.py, src/porygon/fastenv_v2.py. You may
run `codex` web search only if it is available to you; otherwise do without. Read only, no jobs, about 30 commands.

The owner will accept only a genuinely stellar idea (S1 to S5 from round 3: at least +5 points with a credible chain, compounding, new for this class of game,
explains past failures, killable in a day). Your job is to decide whether luck-free self-play qualifies, and if it does not, to make it or replace it.

At most 1,500 words, plain English, final message:

1. CORRECTNESS. Is the correction exactly unbiased as implemented in luck.py? Check: rejected choices and trapping, battles ending inside a universe, the
   simulator's own random state, trackers replayed from logs, seat two's forced switches, the first turn of a playout. Find the bug if there is one.
   Is it exactly unbiased as a per-decision ADVANTAGE for PPO with clipping, 7 epochs and normalisation? State the estimator you would actually use, as a formula.
2. SIZE. How much of the outcome variance can it remove with our current critic? Derive a prediction BEFORE seeing the result, for both seats' critics with K = 8.
   Give a point value and a range for the variance ratio. Then: what does that mean for gradient noise, given that position sampling also contributes?
3. THE STRONGEST ATTACK. Most importantly: does lower advantage noise turn into win rate here, or is PPO's progress limited by something else? Use the plateau,
   λ = 0.5 being worse, K2 and the 5 billion decisions. What single quick measurement on the CURRENT network separates "noise-limited" from "bias-limited",
   "capacity-limited" and "at equilibrium"?
4. UPGRADE IT. If it is merely a better estimator, what would make it a different KIND of learning? Think about what becomes possible, not just cheaper, once a
   single battle yields an almost noise-free verdict on every decision in it. Be bold and concrete.
5. SCORE S1 to S5 for the upgraded version, and say whether you would stake the main run on it.
