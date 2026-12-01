# K3 Stage 0 — attention-pool critic against a fresh mean-pool critic

Pre-registered before any Brier, ranking accuracy, or training loss on this sample was computed.
Council session 2026-11-28-kimi, item K3. The production player is not changed. A GO here is the only result that authorises Stage 1.

## Question
With the cd@2030 trunk and policy frozen, does a freshly initialised attention-pool value head beat a freshly initialised mean-pool value head, trained identically on the same battle-disjoint self-play outcomes?

## Data
Checkpoint `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9q-cd2030/final/02035041391.pt`, md5 `55940b3f79245514c8444bf57972487c`. The trunk width must be 256 and the value hidden size must be 256, generation 9. Any other shape is a harness failure.

Self-play of that frozen net against itself. No pool, no baseline bot, no logged search games. Shaping is `(0, 0, 0)`. The label is the seat's own terminal `win` in `{-1, 0, +1}`, mapped to `(win + 1) / 2`. A tie is 0.5. The reward channel is not the label. The encoder follows the checkpoint flag `own_tera_visible` (absent means the v2.1 encoder). Temperature is 1, the trainer's on-policy sampler: softmax of the masked logits, then a CPU multinomial from a generator seeded with `8281401`. Evaluation temperature 0.5 is not used for this sample.

Collection uses 4 fastenv workers and 32 battles per worker, seed `8281401`. Trunk forwards are chunks of 128, eval mode, no dropout seed. The forward does run the checkpoint value head; its logit is discarded. Stored features are the post-norm field token, the 12 post-norm mon tokens, the live own-active token, and the live opponent-active token, in float32. The live active token is `present * active * (1 - fainted)` times that side's mon token, the same product the policy uses. A row whose sampled action is illegal, or whose features are non-finite, drops the whole game.

The keep mask drops a fainted mon (`present` and `fainted` both set) and an empty slot on our side. An unseen opponent slot is kept, including one whose `fainted` flag is set while `present` is 0.

## Split
The game id is the fastenv id `<worker seed>:<battle position>:<k>`. Both seats share it. `k` advances when side 0's terminal row is seen, which is the host order: side 0's terminal row, side 1's terminal row, then the next battle. A game whose id has `crc32 % 5 == 0` is test. The rest are train. The same id cannot be in both files. That check runs before any head step.

Collection stops when the train file has at least 2,000,000 decisions and each split has at least 2,000 battles. The last completed game may push the train file over 2,000,000. Decisions still open at the stop are discarded. More than 6,000,000 stored decisions before those minimums is a harness failure. A game with no decisions is empty. More than 5% empty games, or more than 1% games dropped for a bad row or a bad terminal value, is a harness failure.

## Heads
Both heads are new. Neither is the checkpoint value head. Construction order under `manual_seed(8281401)` is the mean head, then the attention head, then the query is drawn `N(0, 0.02)`.

The mean head's input is `cat(field, mean of all 12 mon tokens)`, including fainted and empty tokens. The attention head's input is `cat(field, own active, opponent active, pool)`. The pool is one learned query dotted with the 12 mon tokens, divided by `sqrt(256)`, with masked keys set to minus infinity. If every key is masked, the pool output is 0. Each head is then `Linear → GELU → Linear → GELU → Linear` to one logit, hidden size 256. The mean head's first linear reads `2 * 256`. The attention head's first linear reads `4 * 256`.

AdamW, learning rate `7e-5`, betas `(0.9, 0.999)`, epsilon `1e-8`. Rank-2 weights have decay `0.01`. Biases and the query do not. Global grad clip `0.5`. Loss is `binary_cross_entropy_with_logits` on the outcome. Batch 4,096. Three epochs. Epoch `e` shuffles with PCG64 seed `8281401 + e` and drops the tail. The mean head steps on a batch, then the attention head steps on that same batch. The trunk is not in either optimiser. No test-set early stop.

## Outcome Brier
Test battles only. The probability is the stable sigmoid of the logit. A battle's Brier is the mean squared error of its decisions, both seats together. Battles then have equal weight. Relative improvement is `(mean-pool Brier − attention Brier) / mean-pool Brier`. If the mean-pool Brier is at or below `1e-8`, the run is a harness failure.

The interval is a paired bootstrap of the battles, 10,000 draws, PCG64 seed `8281402`. A draw whose mean-pool Brier is at or below `1e-12` contributes 0. The reported ends are the type-7 2.5 and 97.5 percentiles, the same ends as `numpy.percentile`.

## Ranking
One thousand fresh games, fastenv seeds `8281500` through `8282499`, one battle per env. Two envs with the same seed play in lockstep. Until the branch, both receive the argmax of env A's masked logits. Ties take the smallest index. The branch is the first decision, in row order, with turn at least 8 and at least two legal actions. Env A plays that argmax. Env B plays the smallest legal index that is different. Each env then plays argmax until the acting seat's battle ends.

The leaf score is the attention head's sigmoid on the acting seat's next decision. It is not the state before the action, and it is not the mean head. A rejected retry, a terminal successor, or a missing outcome drops the pair. Those drops are protocol skips, not harness errors. Equal outcomes are scored and are not decisive. A probability gap of `1e-6` or less is a wrong ranking. Accuracy is the fraction of decisive pairs whose higher probability matches the higher outcome. The interval is a bootstrap of accuracy minus one half, 10,000 draws, PCG64 seed `8281404`, type-7 ends as above.

The pre-branch lockstep must agree on slots, turns, flags, and masks. A disagreement, a timeout at 1,500 steps, a row with no legal action, or an exception is a harness skip. More than 20% harness skips is a harness failure. Fewer than 200 scored pairs, or fewer than 200 decisive pairs, is a harness failure.

## Decision
`DECISION: FAILED` if the harness did not measure the question: the checkpoint, the GPU name `A30` or `A40`, the official arguments, a crash, a split leak, the row cap, the empty-game share, the error share, or the ranking sample sizes above. A failure does not start Stage 1.

Otherwise `DECISION: GO` only when every clause holds:

- relative Brier at least 0.02
- the lower end of its 95% interval is above 0
- the lower end of the ranking interval is above 0

If any clause fails, `DECISION: KILL`. A kill does not start Stage 1.

Smoke and the one-batch self-check are not inputs. They do not write the verdict.

## Stage 1, only after a GO
Stage 1 is a separate job. It is not this script. The rule is fixed here so the sample size is not chosen after Stage 0.

Four thousand duplicate pairs. A pair is two games with the same teams and the seats swapped. The old leaf is the checkpoint value head. The new leaf is the attention head this Stage 0 run saves. Both roots use the frozen checkpoint policy. `lookahead2.py` and `model.py` stay unmodified. A wrapper may replace the leaf logit only.

Search settings for both players: 8 worlds, 1,000 regret-matching iterations, `min_prob` 0, batch 2,048, margin 0.03, temperature 0.5, not deterministic. Worlds 8 is the council leaf setting, not `LookaheadPlayer`'s default of 4. A pair that does not finish is a harness failure of that pair. More than 5% failed pairs is `FAILED`.

`Δ` is `(win rate − 0.5) * 100`, with a tie counted as half a win for the new leaf, over both games of every pair. The interval resamples pairs, not games, with the same type-7 percentile. Stage 1 `GO` requires `Δ` at least 1.5 and a lower end above 0. The two players must request the same leaf budget. If their median leaf counts differ, or the ratio of median seconds per decision is outside `[0.9, 1.1]`, the result is `FAILED`. A Stage 1 `GO` is recorded. It still does not edit the production player inside this measurement.

## Code
The decision is `verdict` in `scripts/netv2_k3/k3_decide.py`, md5 `450b6bcc5d75beeac1e04a74df5b87ce`. The heads are `scripts/netv2_k3/k3_heads.py`, md5 `e1b4f076ecf0e08195390c818aa5ebec`. The runner is `scripts/netv2_k3/k3_run.py`, md5 `927b72dc121ad5bb6c6819e780ad490c`. The driver refuses to start the official sample if any of these, or this file, has a different md5.

## What this does not do
It does not step the trunk or the policy. It does not write the new head into the player. It does not run Stage 1 inside the Stage 0 job. It does not land on the A30 or A40 training jobs. The data-host A16 and the GPU Dojo VM are both fine.
