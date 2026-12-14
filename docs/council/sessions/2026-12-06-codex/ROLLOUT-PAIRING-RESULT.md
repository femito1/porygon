# Request-aligned rollout pairing

**The efficiency gain is unresolved.** Aligning policy draws by public
turn and request type produced a within-root variance ratio of **1.067**
relative to the existing sequential pairing. A paired bootstrap across
48 eligible roots gave a 95% interval of **0.871 to 1.296**. The registered
advance rule required a ratio at most 0.85 and an upper bound below one.

Both modes generated the same 192 originals, the same qualifying roots,
and the same initiating moves and simulator seeds for 576 paired draws.
All 2,304 continuation trajectories finished. The sequence and request
runs took 157 and 161 seconds on the local CPU with the frozen 605M
model in both seats. The point estimates of switch minus stay were
−3.26 and −2.47 percentage points. The two estimates share original
positions and serve to describe the variance test.

The implementation and unit check showed that an extra forced request
does not shift the ordinary-move draw on a later turn. Terminal variance
depends on how moves and states diverge after the root. The observed
ratio gives no basis to adopt request-aligned draws as the default.

[Registered protocol](../../../../scripts/netv2_early_turn/ROLLOUT-PAIRING-PREREG.md)
· [Matched traces, timings, and verdict](evidence/rollout-pairing)
