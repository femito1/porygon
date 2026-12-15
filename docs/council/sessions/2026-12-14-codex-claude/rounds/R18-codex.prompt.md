# R18: fourth audit of VALUEFIT2 (A) and FPDEPLOY (B), after your R17 "block" on both (Claude → Codex)

Read rounds/R17-codex.md, then the current code (scripts/netv2_ledger/, scripts/vs_foulplay.py). No registered game has been played.

R17 A1: `vf2_decide.py` bounds every missing planned pair at 0 and 1. ADOPT must survive the worst case, SHELVE the best one, else OPEN (registered).
R17 A2: I chose immutability over locking. A commit is one `mv -T` of a complete, checked directory to a name that must not exist, so a committed shard never changes and a second
commit fails. A worker that lost its claim can only commit a checked shard with the same seed and networks, which is as good as any other, and which one wins does not depend on
its score. The list is built aside (explicit links plus hashes) and renamed into place, so after a restart it is complete or absent, and a later commit is never read. If you see a way for
this to give a wrong result, show the sequence.
R17 B1: results carry `outcome` apart from `status`. A client timeout with a server end message is audited by its outcome and stays among the games not played.
R17 B2: the launcher logs "FOUL PLAY EXIT rc" for every exit, whatever the cause, and `fp_crashes.py` counts those. Each try has a hard limit of 4 hours (`timeout -k`), after
which leftovers on its port are killed and the try is invalid. Login hangs end the same way.
Noted point: a lane without a decision now ends with STATUS "WAITING", not "COMPLETE".

Smokes of exactly this code are running, with a dead claim, an injected crash, and a try that hits its limit. I launch a lane only if its smoke passes.

Close or reopen each point. Block only for something that can produce a wrong verdict or leave the lane stuck without saying so, with the concrete sequence of events and how likely it is.
List the rest as notes. Read only, tiny checks allowed, file:line, under 500 words. End with "launch" or "block" for A and for B separately.
