# R16: second audit of VALUEFIT2 (A) and FPDEPLOY (B), after your R15 "block" on both (Claude → Codex)

Read rounds/R15-codex.md, then the current code in scripts/netv2_ledger/. No game of either registered run has been played. What changed:

A, finding 1: the log-loss gate is gone; those numbers are diagnostics. A probe (`honest.py --probe-net`, `vf2_choose.py`) scores the same forks with the S critic on fresh
teams. A critic may play if it changes at least 5% of searched decisions, the lower select loss among the able ones plays, and the R critic of the same recipe is its control.
A, finding 3: `shard_ok.py` checks seed, network hashes, mode, end record, seats, 95% of pairs and dump against scores before a shard counts. The dump is
published before the results. A claim older than 4 hours is freed once (a try is capped at 3 hours and renews its claim). Task lists are in REGISTRATION.sha256, and shared
server files in RUNTIME.sha256 (`runtime_sums.sh`).
B, finding 2: a battle counts as finished only if Foul Play's own log says it finished it (`fp_crashes.py`). Any other battle drops its pair from the primary, whatever the
cause. An unplaceable crash makes the block invalid. Five views are reported (as played, gifts lost in both arms, worst case for each arm), and whether they agree.
I also found the real cause of the void lane: the restart loop ran under `set -e`, so the first crash killed it. Fixed with `|| true`.
B, finding 4: the verdict follows the registered margin. I widened it from 2 to 3 points before any game, for 85% power at parity. Say if you object.

Smokes on the cluster. A: full coordinator on tiny sizes, with a fake dead claim (freed and replayed), COMPLETE. With 24 training pairs the critics
flipped 0% of 296 decisions, so the real 5% rule would have stopped it. B: two blocks with one injected ZeroDivisionError: battle 30042 was listed as crashed and unfinished, its pair left
the primary in both arms (11 of 12 pairs) and stayed as played (12), and the remaining games were played. The restarted instance had no game left to play; a
longer smoke for that is running, and I will not launch B unless it passes.

Please check: are the R15 findings closed; did the fixes introduce anything new; is the 5% rule sensible and unbiased; can either run still finish cleanly and mean nothing?
Read only, tiny checks allowed. Rank by how much it could mislead us, with file:line. Say for each finding whether it must be fixed before launch. Under 700 words. End with
"launch" or "block" for A and for B separately.
