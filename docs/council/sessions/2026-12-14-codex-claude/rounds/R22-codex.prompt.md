# R22: check of one change to FPDEPLOY (B) before launch (Claude → Codex)

VALUEFIT2 was launched as you approved it. For B the user asked for more speed. Current scripts/netv2_ledger/{fpdeploy_run.sh,accel.sbatch,FPDEPLOY-PREREG.md}; `git diff HEAD~1`
shows the change. No registered game of B has been played.
Blocks can now be shared by lanes: the data host (K=6) and an extra Slurm job (K=20, or 24 on 30 CPUs). A lane claims a block with mkdir, plays both networks and all tries of it, and writes
its own STATUS.LANE. Each lane runs `decide` when it has no blocks left; it says NONE YET until all 8 blocks are there, and the last lane writes the decision. Foul Play's iterations are
fixed, so its strength should not depend on the machine; inactivity losses are recorded per game either way. A block claimed by a lane whose job ended stays claimed, and
then I release it by hand (no decision can come out without it).
Can this give a wrong verdict, or a lane stuck silently? Same bar as before. Read only, under 200 words. End with "launch" or "block" for B.
