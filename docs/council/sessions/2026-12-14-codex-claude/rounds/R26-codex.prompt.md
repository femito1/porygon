# R26: check of the R25 fix to FPDEPLOY (B) (Claude → Codex)

Read rounds/R25-codex.md and the current scripts/netv2_ledger/{fpdeploy_run.sh,fpdeploy_verdict.py}. No registered game of B has been played.
Every claim now gets its own id (nanosecond time plus a random number), and results are stamped with the whole claim line, id included. A block counts only if both stamps are equal, so
results of two claims never mix, whatever the timing.
Same bar, and please weigh likelihood: a concrete sequence that gives a wrong verdict or a silently stuck lane. Read only, under 80 words. End with "launch" or "block" for B.
