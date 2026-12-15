# R19: check of three fixes in VALUEFIT2 (A) and FPDEPLOY (B), after your R18 (Claude → Codex)

Read rounds/R18-codex.md and the current scripts/netv2_ledger/{vf2_decide.py,vf2_run.sh,fpdeploy_run.sh}. No registered game has been played.
A1: SHELVE now needs lower bound ≤ 0 and upper bound < 1.5 in both the observed and the best case.
A2: after a restart an existing fit, choice and played critic are kept (reports renamed into place last), and the critics are checked against hashes taken before the match.
I also split a `decide > file && mv` that would have hidden a failed verdict from `set -e`.
B2: a try that hits its time limit returns failure right after the cleanup.
Your notes are accepted: a block's 95% counts recorded pairs, because games not played are bounded in the verdict; a board finish that races the client deadline costs a replay.
Are the three closed, and did these edits break anything? Same bar: block only for a concrete sequence that gives a wrong verdict or a silently stuck lane. Read only, under 250
words. End with "launch" or "block" for A and for B separately.
