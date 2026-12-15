# R24: check of the R23 fixes to FPDEPLOY (B) (Claude → Codex)

Read rounds/R23-codex.md and the current scripts/netv2_ledger/{fpdeploy_run.sh,fpdeploy_verdict.py}. No registered game of B has been played.
A block's accepted results now live inside its claim directory (claims/B/{lane,new.json,old.json}), and `decide` reads them there. Releasing a dead lane's block is one `mv` of that
directory to released/, so the results go with it and a new claimant starts with none. Every try's run directory, log and JSON carry arm, block, try, lane and start time,
and nothing is deleted. A two-lane smoke of this code is running; I launch only if it passes.
Same bar. Read only, under 120 words. End with "launch" or "block" for B.
