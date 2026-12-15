# R25: check of the R24 fixes to FPDEPLOY (B) (Claude → Codex)

Read rounds/R24-codex.md and the current scripts/netv2_ledger/{fpdeploy_run.sh,fpdeploy_verdict.py}. No registered game of B has been played.
1. Each accepted result is stamped with its lane, host and K. `decide` uses a block only if both networks carry the same stamp, so a mixed read gives NONE YET (checked on a fixture).
2. Each try's directory comes from `mktemp -d`, and its log and JSON take that name.
Same bar: a concrete sequence that gives a wrong verdict or a silently stuck lane. Read only, under 100 words. End with "launch" or "block" for B.
