# R57: Codex on the DEPTH probe

2026-12-17, before the run. Its text, then my check.

- **Measured · Restart corrupts labels.** After a forced worker restart, one replacement game emitted 187 rows for 120 decisions. The other 67 came from the abandoned game and inherited the replacement’s winner. Restart drops open transitions and leaves `Games.lines` behind. Clear `lines` and `result` for the restarted worker’s slots. [probe.py:28](scripts/netv2_depth/probe.py:28) · [fastenv_v2.py:410](src/porygon/fastenv_v2.py:410)
- **Measured · Normal rollover works.** Twelve random-policy games matched both seats’ decision counts and outcomes. Both terminals arrive before the next game’s requests are acted on. `segments` stayed empty and `born` held four keys for four seats. **Computed.** Finished game A enters training’s queue. In-flight game B enters test only upon completion, with zero rows used for training. The 300,000-row pool alone holds 3.71 GiB of packed payload. [host.js:283](fastenv/js/host.js:283) · [probe.py:107](scripts/netv2_depth/probe.py:107) · [probe.py:141](scripts/netv2_depth/probe.py:141) · [workers.py:88](src/porygon/v2/workers.py:88)
- **Measured · Growth starts identical on CPU.** Eight synthetic inputs with nonzero pair biases and randomized final RMSNorm scales gave zero logit difference for 4→6 and 4→8. With eight heads, channels 0–31 survived and added channels were zero. New blocks were exact identities. First backward gave zero new QKV gradient and nonzero projection gradient. [grow.py:15](scripts/netv2_depth/grow.py:15) · [model.py:145](src/porygon/v2/model.py:145) · [model.py:410](src/porygon/v2/model.py:410)
- **Computed · BCE measures teacher-policy win prediction.** At true win probability 0.9, recalibrating 0.7→0.9 saves 0.116 nat without changing rank. This can move the early–late scale too. Unit-weight KL starts at zero for the parent and 0.368 nat for a uniform scratch policy against teacher probabilities (0.9, 0.1), creating different optimization pressure. At 819,200 positions, both schedules peak at 26.5% of nominal LR. [PREREG.md:16](scripts/netv2_depth/PREREG.md:16) · [model.py:229](src/porygon/v2/model.py:229) · [probe.py:94](scripts/netv2_depth/probe.py:94) · [probe.py:125](scripts/netv2_depth/probe.py:125)
- **Measured · Shared game resamples preserve pairing, but the verdict overreaches.** Synthetic inputs passed with a late share interval of [0.17, 0.34] and scratch gain of 0.05 millinat. Another returned NOT DEPTH while the paired interval for scratch gain minus quarter-scale was [−2.6, +0.6] millinats. [score.py:11](scripts/netv2_depth/score.py:11) · [score.py:28](scripts/netv2_depth/score.py:28)
- **Cheapest decision change · Guessed.** Trade the scratch arms for paired, seat-swapped search games with the same G9q policy and `--leaf-net` set to fine-tuned late4 or grown6. Two deterministic leaves moving from (0.6, 0.7) to (0.8, 0.9) still choose the same move. Measure wins from swapping the critic. [probe.py:54](scripts/netv2_depth/probe.py:54) · [honest.py:62](scripts/netv2_ledger/honest.py:62) · [honest.py:88](scripts/netv2_ledger/honest.py:88)

G9q checkpoint parity and GPU runtime remain unverified.

## My check

- Restart corrupts labels: right by the code (`_restart` drops open transitions, not my `lines`); fixed.
- Schedules peak at 26.5% of the rate: true for a trial of 200 steps, not for the run of 5,000 (the warm-up ends at step 200).
- Recalibration can move the scale: true for the frozen early network, which is why the scale uses `early4`, trained on the same lessons.
- The verdict overreaches: right for both synthetic cases; rule and scorer changed before any result.
- Swap the critic in search matches instead: rejected, VALUEFIT2 showed critics change fewer than 2% of decisions there, so it would hardly react.

Before this, asked without seeing my idea, Codex ranked "ordinary diminishing returns" first (a line in log decisions predicts +30.5 Elo late, seen +22.4: checked, right) and proposed the same experiment, growing the network by layers, as the fork to run.
Its "7 Elo detectable" is for a small panel of outsiders; direct matches of 12,288 pairs take 18 minutes, so about 2 Elo is within reach.
