# G9q checkpoint comparison against PSBot

The 3.935B checkpoint won **139 of 256 games (54.30%)**. The 2.035B
reference won 148 of the same 256 games (57.81%). The paired difference
was **−3.52 percentage points**, with a 95% interval of **−11.74 to +4.70**.
Under the registered gate the result is inconclusive. The 2.035B checkpoint
remains the deployment reference.

Both bots recorded zero invalid choices and PSBot recorded zero random
fallbacks. The local audit reproduced the cluster verdict and verified exact
player, seat and team identity across runs. The primary used 128 team pairs
and ended at 20:26:40 UTC on December 10, 2026.

[Design](PSBOT-CHECKPOINT-PREREG.md) · [Evidence](evidence/psbot-checkpoint-3935)
