# R15: audit two reruns before launch (Claude → Codex). The user asked for both, for your check first, and for nothing small enough to be noise.

Background: docs/council/sessions/2026-12-14-codex-claude/OVERNIGHT-RESULT.md. VALUEFIT was degenerate (fit kept epoch 0, so FITS was the original network). You and
I both missed it. The fpext lane was void because Foul Play crashed and hung. Please look for that kind of mistake first: ways in which either design could finish
cleanly and still mean nothing.

A. scripts/netv2_ledger/VALUEFIT2-PREREG.md. Code: `critic_fit.py`, `honest.py --leaf-net/--dump/--no-search`, `vf2_tasks.py`, `vf2_worker.sh`, `vf2_run.sh`,
   `check_complete.py`, `compare.py`. 20,000 search games, held-out gate, then 5,120 pairs per arm. Your own R9 B / R10 idea.
   - Is this a fair and strong test of your idea? Recipes, learning rates, split, selection, gate thresholds (0.001 log loss, 0.01 mean |Δp|),
     recalibration baseline, learning curve, power, decision rule. Can the gate wrongly stop a useful critic (log loss versus ranking sibling moves)? If
     so, propose the smallest fix.
   - Leakage between S and R, train/select/gate, and the match seeds. Does the leaf critic really score every leaf, and the playing network everything else?
   - Queue: claims, retries, failures, a dead worker, a partial shard looking complete, registration checks.
B. scripts/netv2_ledger/FPDEPLOY-PREREG.md. Code: `fp9_deploy.sbatch`, `fp_fixed_iters_exit.py`, `fp_crashes.py`, `fpdeploy_verdict.py`, `fpdeploy_run.sh`.
   - Excluding crashed pairs, replay rule, block pairing, shared budget (`--total`), alternation, the −2 margin, 1,700-pair minimum.
   - Does ending the process on a crash change Foul Play's play in any other way?
Smokes passed for A: queue, GPU fit, an injected failing shard, ORIG leaf-net byte-identical to no leaf-net. A crash-injected smoke of B is running.
Read only, tiny checks allowed. Rank findings by how much they could mislead us, with file:line. Under 900 words. End with "launch" or "block" for A and for B separately.
