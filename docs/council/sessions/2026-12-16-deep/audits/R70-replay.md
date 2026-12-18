# R70: Codex on the repairs of R69 (commit b05c2398), and my check of each claim

2026-12-18. Codex's verdict: FIX FIRST. No registered game had been played. Codex ran the audit tests (30 passed) and both mocked jobs (passed). Each claim was checked before anything was changed; "test" means that the probe is now in `tests/test_fp_audit.py`.

| # | Claim | My check | Done |
|---|---|---|---|
| 1 | Under `set -e`, a Foul Play instance that ends with an error ends its restart loop too, so it stays away and the arm still scores. My rejection of R69 6d relied on that restart | Right, shown by running the loop: it ended with 17 | The loop survives and writes the exit code (test). The number of restarts is printed with the audit; it does not decide fitness |
| 2a | The final iteration check can fail open: if the mismatch file cannot be written, the arm goes on to the audit on an earlier `ITERS_OK` | Right, shown by running it | The watch and Foul Play are stopped first, the old `ITERS_OK` is removed, and the arm stops unless the final check passes and is written down. Four cases run by hand: good, bad, bad and unwritable, good and unwritable; only the first goes on |
| 2b | Watch and final check share one temporary file; a failed `mv` counts as success | Right | A file name per process; "not written down" has its own exit code |
| 2c | A wrong count in the last, unfinished block is not seen | Right, shown by running it | `--final` judges that block, and a restart closes the open block (test) |
| 3 | The two jobs can pass against different registrations | Right by reading | Each job keeps its lists from before and after the games; the scorer takes the committed hash as an argument and refuses a job with any other (test) |
| 4 | The server is still stopped by its port, which another job can hold | Right by reading; it needs two jobs numbered 800 apart on one machine within seconds | Only a server with our job number in its environment is stopped |
| 5a | Every client prints its total of wins into its log | Right | `--no-totals` on this path |
| 5b | `facts()` computes scores during the audit | Right, and I leave it: nothing prints them, and scoring exactly what was audited was R69's request (1f) | The design now says "no script prints a result", not "computes" |
| 6 | Design text: one job's gate is 24 games per arm (12%, not 6%); the watchdog can cut a step, and uses half the clock at 12 s or less; admission still allows harm; the list covers only its files | Right; 1 - 0.05^(1/24) = 11.7% | Text corrected |

Also found by me: `scripts/netv2_rare/eval.sh` (matches of the training fork) counted its processors after setting `OMP_NUM_THREADS=1`, which `nproc` obeys, and so asked for 0 workers. The match program then chose its own number, so its trial run was not harmed. Repaired.
