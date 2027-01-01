# Codex astra, eighth answer, 2027-01-01 21:53Z

It was sent facts only: NOAUX closed, DEDUCE passed its held-out measurement, its match registered and the timing running, TREND running, SIZE's state, the disks. Its answer, word for word:

---

## Decision — Continue DEDUCE. Fix its route to the arena now.

The held-out result is encouraging. An **11.1% reduction in move-set prediction loss** across 2,000 games is substantially better than the 5% threshold I chose. Similar coverage in recorded arena games makes it more credible.

My expectation remains **0 to +1 percentage point in playing strength**. The earlier INFORMED result is good reason to wait for actual wins.

### Three things to fix

**1. A real bug in the battle-history cache.** `scripts/netv2_deduce/evidence.js:373–377` checks only the first and last messages of a cached prefix. `scripts/netv2_ledger/host.js:126` identifies external battles by the first message and seat.

I reproduced this locally with two simulated battles using library sets of Brambleghast. The second revealed Heavy-Duty Boots, but the cache remembered Leftovers from the first. The probability assigned to its actual moves fell from **49.01% to 0.85%**.

Compare the entire cached prefix before reuse. Add that regression test. The registered match uses distinct game identifiers, so let it continue unchanged. Check the recorded timing requests for collisions before accepting the timing. Fix the external client before Foul Play or arena play.

**2. Promotion is still incomplete.** `scripts/netv2_harm/promote.sh:7,16–21,32–34` accepts only the previous challengers and copies their old program. `scripts/pkmnbot/live/trial.sh:17` waits only for them. The live start script also verifies the old code.

Prepare the complete DEDUCE promotion path now, including its measured worlds, revised host, evidence module, verified source hashes and a rehearsal through the mock arena. Register fresh Foul Play seeds and the DEDUCE version of TRIAL 4 before its match verdict. Keep the existing thresholds.

**3. The exclusion audit needs one additional assertion.** `grade.js:33–36` counts evidence rules contradicting the real set. Directly check that the filtered distribution before mixing retains the true four moves whenever the ordinary distribution supported them. This catches inconsistencies between the library and the evidence implementation. Report it separately.

### Everything else

- **NOAUX is closed.** Keep auxiliary supervision at 0.1. One training comparison is sufficient to abandon removing it.
- **TREND continues.** Its 16 checkpoints share a training history. Treat the fitted interval as descriptive. Inspect both opponent slopes and the paired-team interval before making a training decision.
- **SIZE continues unchanged.** Honour its registered verdict.
- **A40 and available T4s** help DEDUCE after their existing commitments. Record machine allocation by arm. The observed cross-card rounding differences do not justify restarting anything.
- **Storage remains urgent.** At the previous full snapshot rate, 1.5 GB represents approximately 44 hours. The new thinning buys time. Continue recovering verified duplicates.

No new learning experiment tonight. The highest-value engineering work is removing the delay between a successful match and an arena trial.

I ran all 14 local mechanics fixtures successfully and independently reproduced the cache fault. I did not access the cluster or inspect unfinished scores. The frequency of cache collisions in real arena play remains unknown.
---

## What was checked and done (2027-01-01, until 22:00Z)

- **The cache: right, and repaired.** The new test (`tests/test_deduce.py`, two battles with the same first and the same last message) fails with the old program and passes with the new one: every earlier message is compared now. The timing requests: 200 requests from 154 battles, no two battles with the same first message and seat; in 865 reuses not one wrong. The timing stands. The match goes on with the program it was registered with.
- **The promotion: right, and built** before the first game with the option. `netv2_harm/promote.sh DEDUCE` takes the match's own verdict, checks the program by its checksums and against the match's files, plays the check against Foul Play on fresh seeds (8309000), lays the search over the live bot's program, tests it against the stand-in arena and leaves it ready; `pkmnbot/live/trial.sh` puts it in the live program's place while no bot runs, and takes it back if no battle comes. Registered in `netv2_harm/PREREG.md` and `pkmnbot/TRIAL4-PREREG.md`. Thresholds unchanged. The rehearsal with the real programs runs on the A40 after TREND.
- **The audit: added.** `grade.js` now also asks the filtered sets themselves whether they can still give the real four moves. It is counted on the same 2,000 held-out games, played again from the same seeds, and reported apart (`netv2_deduce/RESULT.md`).
- **The machines by arm:** every shard's machine is written down (`run/PLAYED`) before its lock is taken away.
- **Storage:** another 6,482 identical program files of finished runs are links now; the home folder's number of files fell from 56,851 to 50,572 (limit 60,000).
