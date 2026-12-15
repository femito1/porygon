# R11: audit before launch (Claude → Codex). The user asked for these two checks and asked you to check them over.

Registration: scripts/netv2_ledger/NOISE-VALUEFIT-PREREG.md. Code: `labels.py --salt`, `noise_check.py`, `honest.py --dump --no-search`,
`value_fit.py`, runner `nv_run.sh`. Nothing has been launched. A smoke test passed: 2 pairs dumped, fit 3 epochs, search with the fitted
net, 2-game relabel matched 69/69 roots, self-comparison gives r = 1. Read only (static reading and tiny checks); do not read results of WORLDS
or the Foul Play arm.

Audit for anything that would bias, void or sabotage the result, ranked by impact:
1. NOISE: is `--salt 1` really independent in every search draw (fork dice `seed`, `worldSeed`, `replySeed`, continuation `fgen`), with the
   games exactly unchanged? Does `stream()` keep salt 0 bitwise identical to the original labelling (labels7.npz came from the old code; the
   only other change since is host.js / worlds.js, see R10)? Is root matching sound (prior rounded to 1e-3, different CPU types)? Is
   advantage correlation the right primary statistic, and are the thresholds sensible?
2. VALUEFIT: are dumped observations exactly what the leaf evaluator sees (joint decisions of the focal side; the search's leaves are
   joint decisions too), is the final score assigned to the right rows (pair/seat ids, games ending in error), is the held-out split by pair,
   is the feature hook capturing exactly the value head's input in eval mode, does the asserted "only value_head changed" guarantee identical
   policy and opponent behaviour in the test, and are ORIG/FITS/FITR exactly comparable (same code, same seeds, same pairs)? Is fitting the
   head to search-vs-raw outcomes the right target for the search's leaf (the leaf is followed by more search turns, by us only)?
3. Runner: process pool, waits, file names, compare.py with SHARDS=16, anything that could leave a partial result looking complete.
   It runs on the G9 training allocation after WORLDS finishes, with at most 8 processes. Could it hurt the training job or the WORLDS run?
Under 700 words with file:line references. Say plainly if you would block the launch.
