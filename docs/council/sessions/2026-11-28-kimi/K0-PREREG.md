# K0 — fixed-turn error decomposition, and the frozen-pool log

Pre-registered 2026-11-30 before any of the statistics below were computed.
Council session 2026-11-28-kimi, item K0. This is a diagnostic. It has no GO rule. It does not start Stage 1, a fork, or a bot change. K1 and K2 are not rerun.

## Question
On fixed-turn, team-matched decisions from logged gen9 search games, where does a one-ply true-world value say the logged action left equity: the raw policy, the production lookahead, or the information-set reply? Separately, does the G9q collector log show the learner beating its frozen pool.

Final game length and the logged game result are not inputs. A state is not selected because the game was short or lost.

## Data
Records: `part-00006.jsonl.gz` and `part-00007.jsonl.gz` under searchlabels gen9randombattle, source contains `6771931`. These shards are the same 366 battle ids used by K1. A record id already seen is skipped. One decision per battle, so this is not K1's row set. The decision is the one with `n_legal >= 2` whose turn is closest to 8. Ties take the smallest message index. Seed `8281301` is mixed into the lookahead draws and the belief draws. It does not choose the decision.

Checkpoint `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9q-cd2030/final/02035041391.pt`, md5 `55940b3f79245514c8444bf57972487c`.

The frozen-pool audit reads `/vol/bitbucket/fr1226/porygon-ws-netv2/runs/g9q/handover-a30/train.log` and nothing else. The collector writes one `wr_frozen` number for every frozen opponent together. It does not record BC-P3's score against the other frozen nets, and this audit does not invent that score.

## Actions
At the replayed decision, with the cd@2030 net:

- `a_pi` is the legal action with the highest raw-net probability. Ties take the smallest action index.
- `a_leaf` is the production lookahead2 action: K = 8 worlds from `search.convert`, 1000 regret-matching iterations, `min_prob` 0. The action is the row of maximum `Q`. Ties take the earliest row, and those rows are ascending action indices.
- `a_pub` is the information-set action from the K1 repair, Z = 4 team hypotheses, the same K = 8 opponent worlds, the same censored leaf. Our `Q` is the solve against the repaired opponent mixture, averaged over the four hypotheses on the actions present in every hypothesis. Ties take the smallest action index. The repair's posterior was killed on calibration. Here it is only a probe. It is not a player.
- `a_play` is the logged action index.

## Equity
One oracle world: `search.convert` with the record's opponent `true_team`, `oracle_all` true. The payoff matrix is the production one-ply matrix in that world, scored by the cd@2030 value head. `V(a)` is the mean of that row over the opponent's legal options. The opponent is not the equilibrium mixture and not a determinized team. `V` is computed for `a_pi`, `a_leaf`, `a_pub`, and `a_play`. A decision whose logged action, or any of the other three, is absent from that matrix is a harness error and is not classified.

## Class
Let `tau = 0.02`. Let the best probe be the maximum of `V(a_pi)`, `V(a_leaf)`, `V(a_pub)`, and `V(a_play)`. Ties break in that order, so a tie with the logged action does not count as lost equity. The gap is `V(best) - V(a_play)`. The spread is the max of the four values minus the min.

A gap above `tau` is lost equity. The class is `policy`, `leaf`, or `opponent`, naming which probe won. A gap at or under `tau` is `uncertainty` when the spread is at or under `tau`, and `aligned` otherwise. The comparisons allow `1e-12` absolute slack, so a value one binary ulp over the boundary stays on the boundary side of `tau`.

## Pool line
Take the last 20 lines of the named log that contain a numeric `wr_frozen` token. Their mean is the pool rate. The label is `TRIVIAL` when that mean is at least 0.70, and `NOT-TRIVIAL` otherwise, with the same `1e-12` slack. Fewer than 20 numeric lines is a harness failure.

## Decision
`FAILED` if errors exceed 20% of classification attempts, or fewer than 200 decisions are classified, or a class count does not sum to the number classified, or the pool line fails, or a required value is not finite.

Otherwise `REPORT`. The report states the five class counts, the lost-equity count (`policy` + `leaf` + `opponent`), and the pool mean and label. A report does not authorise Stage 1, K3, K4, K5, or K6. Those items have their own pre-registrations.

Smoke is one decision. It checks that the four values are finite and the class is one of the five names. It is not an input to the report.

Official runs refuse a CUDA device whose name matches `\bA[34]0\b`. Overlap is the data-host A16 only.

## Code
`scripts/netv2_k0/k0_decide.py` and `scripts/netv2_k0/k0_run.py`. The runner calls the K1 repair helpers for the information-set probe. It does not modify them, and it does not modify `lookahead2.py`.

## Out of scope
No training. No games. No use of the logged win or the final turn count. No A30 and no A40. Gen4 is not in this run.
