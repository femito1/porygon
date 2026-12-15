# R23: check of the R22 fixes to FPDEPLOY (B) (Claude → Codex)

Read rounds/R22-codex.md and the current scripts/netv2_ledger/{fpdeploy_run.sh,accel.sbatch,FPDEPLOY-PREREG.md}. No registered game of B has been played.
1. DECISION.json and COMPLETE are written only for a final verdict; "NONE YET" stays in the lane's own files.
2. A claim records lane, host and K, and only that exact lane resumes it. Whoever newly claims a block first moves any earlier result of either network out of blocks/, so a block
   never mixes machines or K. After I release a claim by hand I also restart a lane by hand; until then its STATUS.LANE reads WAITING or FAILED.
3. accel.sbatch returns the runner's status. The two accel jobs already queued run the older spooled copy, which masks it; for them I watch STATUS.LANE, not Slurm's state.
Same bar. Read only, under 150 words. End with "launch" or "block" for B.
