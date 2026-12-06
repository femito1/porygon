# Evaluation tools and early-game diagnostic readiness

Hydrogen Low supplied a read-only inventory on2026-12-06. The orchestrator reviewed the relevant callers and fixed-budget wrapper. This is an inventory, not a completed continuation experiment.

| Need | Reuse | Required check / limitation |
|---|---|---|
| Raw-network duplicate pairs | `scripts/wsp/spd_h2h.py` run/merge; P1's `verdict-chain.sh` is the durable-driver example | Preserve sibling `spd_host.js`, pinned v2 source/JS/Showdown, rawT0.5. Audit expected unique pair IDs, two valid games each and truncations; mere shard existence is insufficient. |
| Search adoption | `scripts/fastenv/netsearch_h2h.py` + duplicate Showdown server | Separate from raw-network gain; no adoption from raw score alone. |
| Foul Play budget | `scripts/wsp/fpcal/fp_fixed_iters.py`, `fp_iters_check.py`; existing milestone confirmation jobs | Nominal200000 per1000ms means2×200000 sampled states normally,4×100000 early, plus engine single-option exception. Preserve schedule and check logs; never compare a changed budget as a policy gain. |
| Fixed-n completeness | `scripts/research/audit_fixed_benchmark.py` | cd3915's nominal1000-game run actually had989 games/494 complete pairs. Require the requested denominator for new headlines. |
| Policy-driven state capture | `scripts/fastenv/exit_la2.py gen`, FastEnv `dump_states` / `dump_streams` | Existing ExIt selection is after finished games and drops some outcomes. Reuse transport, not that selection rule, for an outcome-independent early-turn study. |
| Random-policy traces | `scripts/fastenv/record_battles.js` | Can generate states, but its random actions do not represent the trained policy's early-game distribution. |
| Existing evidence | repository fixture/replay metadata and K0 probe artifacts | No verified local corpus suitable for the proposed independent early-turn continuation evaluation was found. This says nothing about unsearched cluster datasets. Full continuation harness remains unimplemented. |

The smallest useful early-game study is a public-turn-selected pilot with100–200 original battles,2–4 legal candidate actions each and several independent rollout seeds/opponent policies. Keep all continuations from one original battle in one statistical cluster. Use no final winner or final length to choose states. Report unselectable early-ending games, ambiguous action rankings and privileged-information diagnostics separately. Collection, legal-information boundaries and reproducible cloning must be checked before claiming action regret. A one-ply critic evaluation is useful for proposing actions but cannot independently validate itself.

Update17:31UTC: the engineering smoke and real CLI/engine preflight passed; the matched training trial
is running under `scripts/netv2_dense_tera/TRAINING-PREREG.md`. See [TRAINING-LAUNCH.md](TRAINING-LAUNCH.md).
The early-turn continuation harness described here remains unimplemented.
