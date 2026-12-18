# R65: Codex attacks the FPFREE2 repairs (2026-12-18). My check of each claim

Prompt and answer: `~/.cache/porygon-cx/R65b.md`, `R65b-out.md` (Codex CLI, read-only, ephemeral). Verdict: **FIX FIRST**. No FPFREE2 game had been played.

| Codex's claim | My check | Holds? | Done |
|---|---|---|---|
| Q4: a ceiling of 300 s cannot protect the clock; the server tells each player its time left after every request, and the client drops that line | `room-battle.ts`: bank 300 s + 60 s grace, +10 s a turn, at most 300; the line `Time left: X sec this turn` is sent privately | yes | `extplayer.py` reads the line. Not Codex's `min(8, R/4, R - 5)`: ours is `allowance` (8 + (R - 40)/8 from 40 s up, R/5 below), which spends a full bank but at 56 s spends no more than the 10 s it gets back. A simulated bank never runs out (`tests/test_extplayer_lock.py`). Without a reading 4 s, less than the gain per turn, instead of the raw network |
| Q3: a battle that is over still queues; the deadline starts after the lock and cannot interrupt a stuck host; a dead host is never replaced | read in `extplayer.py`, `deepplayer.py`, `ledger.py` | yes | the deadline counts from the arrival of the request; the network's own choice is kept before the search starts; a watchdog kills a host that hangs; any error kills the host and the next decision starts a new one; a finished battle is neither searched nor answered |
| Q1: permanent formes (Ogerpon, Terapagos, Palafin on the bench, Morpeko with Tera) are rebuilt wrong | my first check looked at the active Pokemon only, so it could not see this; a wider one did | **yes, my "after, none" was too strong** | `importer.js` rebuilt around the original, public and current species. The wide check also compares the bench, fainted Pokemon, public description, types, base stats, health and ability |
| Q1: Slow Start is wrong after Neutralizing Gas leaves | right in the source, but the Gas cannot occur in gen9 random battles: `sets.json` gives Weezing and Weezing-Galar only Levitate | not reachable | nothing |
| Q1: the validator strips silent `detailschange` lines; `parseStream` ignores `replace` | both read | yes | the wide check covers switching and fainting directly. Live Illusion worlds are still refused, not repaired |
| Q7: the audit passes damaged runs (extra row, wrong room, overwritten timeout, no decisions) | read in `fp_audit.py` | yes | rewritten; `tests/test_fp_audit.py` damages a good run in 16 ways and all are refused |
| Q7: `fpfree_run.sh` reports "exit 0" after a failure because of a subshell | the cause is `\|\| true` in `fp9_deep.sbatch` | right effect, wrong cause | the audit decides, not the exit code |
| Q7: my wording claims more than the evidence | yes: no timed-out request was identified | yes | `FREE-PREREG.md` reworded |
| Q5: the finished FPMIX is no fair comparison for a repaired FREE | importer, simulator, fallback and cores all changed | yes | both arms are played again with the same code |
| Q6: the timing scripts can measure the speed-up, not explain the 26 lost games | yes | yes | to be reported as that only |
| Q2: no leak of hidden information | Codex's reading of `host.js`, `deep.py`, `worlds.js`; mine agrees | yes | nothing |

## A fault I added and caught

My first rebuilt importer wrote the public description before it changed the species. The simulator check then differed in the first request for 37 of 377 sampled worlds (263 of 414 and 102 of 389 in the runs rich in such Pokemon),
while my forme check passed, because it did not compare that field. Both are repaired, and the field is now compared.

## Numbers after the repairs (2026-12-18 16:33Z)

- `formes_check.js`, 4 x 60 games with teams that hold these Pokemon (seeds 61-64): 164,788 comparisons right, 57 wrong, all of them the missing word "shiny" on Morpeko.
- `validate.js` (seeds 911-916, 941, 942): 3,153 positions, 3,133 identical to Showdown to the end, 20 refused, none different.
- Deadlines on 15 real positions, GPU shared with another job: without a limit 12.2-12.5 s each; with 8 s at most 0.93 s over, 14 of 15 cut short, all 15 choices the same.
  With 4 s at most 1.31 s over, all 15 searched, 12 choices the same; with 2 s 0.99 s over, 5 searched, 9 the same; with 1 s 0.98 s over and with 0 s 0.12 s over, none searched (the network's own move), 7 the same.
  After its host was killed the searcher started a new one and answered. This tests behaviour; the GPU was shared, so it is not a timing. 15 positions are too few to say what a shorter limit costs in strength.

## Correction (R66, same day)

Two repairs above did not work as I wrote. The clock reading reached the client only after each decision, so every limit in a real game was the one without a reading. And Pressure was lost by my rebuilt importer. Both are repaired: `R66-fpfree2.md`.
The limit of 2% on decisions cut short is gone; see there.
