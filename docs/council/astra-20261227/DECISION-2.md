# Astra's second decision, 2026-12-29 23:41Z

Word for word. It answers facts only (COUNTER closed, machines free, what runs); no recommendation of mine was given. What was done with it stands at the end.

---

**Start the next promotion test tonight.** We have two potential challengers arriving within a day. Use the available cards to play the incumbent's half of the comparison in advance.

COUNTER stays closed. The arena's measured 51.6% is encouraging, but the rating gap to first place is still 103.7 points. We need substantial improvements.

## 1. Machine assignments

| Machine | Decision |
|---|---|
| dove01 | Start 2,400 fresh duplicate pairs with the current incumbent immediately. No long successor. |
| dove02 | Finish SIGHT reference, play the remaining 3,600 incumbent pairs, then cool and evaluate the new main checkpoint. |
| hopper | Continue sighted G9q uninterrupted. |
| A40 | Finish TERAMATCH. Then follow the decision table below. |
| dove03/04 | Finish SIZE exactly as registered. |
| gpuvm36 | Keep the current bot and account settings. |

**Queue dove02's successor now.** `reference_home.sh:27–32` exits when reference finishes. Request 24 cores and 48 GB.

COUNTER measured approximately 216 pairs per T4-hour excluding timing. SIGHT reference is currently achieving 264. Therefore, estimated incumbent costs are 11.1 hours on dove01 and 13.6 hours on dove02. This should finish around the time the new checkpoint arrives.

Do not renew dove01 automatically. SIZE's two finals request 20 cores each (`final.sbatch:5`), leaving exactly 24 of the 64 available for dove02.

## 2. Register the incumbent comparison before playing

Call this **MAIN7085**.

- Incumbent is SIGHT `7969697382c42b9d`, with the corrected weight calculation.
- Challenger is the first regular G9q checkpoint at or above 7,085.69M decisions, expected around 7,090M.
- Preserve that checkpoint independently as soon as it appears. The home rescue service keeps only two (`memwatch.sh:14–15`).
- Cool a separate copy for 5M decisions with the existing SIGHT cosine cooldown, preserving optimizer, EMA and pool. Start preparing the pool before the checkpoint arrives.
- Both arms use identical corrected code, 64 worlds, eight turns, the existing mixed replies, and COUNTER off.
- Use the existing searching opponents P3 and G9P4, 3,000 duplicate pairs each. Proposed fresh seeds 8451000–8451374 and 8451500–8451874, eight pairs per shard. Verify uniqueness before registration.
- One score, after all games. Equal opponent weights, paired differences and a two-sided 95% interval.

**Advance if the lower endpoint exceeds zero and neither opponent's estimate is below −0.5 points.** Otherwise retain SIGHT and continue the main training. No extension of this test.

The estimated half-width is approximately 1.1 points from the previous SIGHT comparison (`SEARCH-RESULT.md:5–14`). I expect roughly 0.5–1.5 points from the extra training, with low confidence.

The historical SIGHT reference remains useful for SIZE. It uses the old damage calculation, so I would not substitute it for this fresh incumbent.

## 3. A40 after TERAMATCH

**Prevent G9P4 from restarting, including in the current allocation.** The inline command returns to ordinary training through `netv2.env.v31:148–161,1533`. Arrange the handover before the verdict. Preserve the successor as recovery capacity until TERAMATCH has finished cleanly.

| Verdict | Next work |
|---|---|
| **ADVANCE** | Immediately run the registered follow-up with search. |
| **CLOSED** | Retire the features. Help finish MAIN7085, then run the search experiment below. |
| **UNDECIDED** | Archive the features without further training. Same machine assignment as CLOSED. |
| **NO VERDICT** | Repair the specific validity failure and recover whatever work the registration permits. |

For ADVANCE, register the searched comparison tonight. Use the two cooled TERAMATCH networks, 6,000 pairs each, and the MAIN7085 seeds and opponents. Control gets 64 worlds. The treatment gets the largest even number fitting control's mean time per request under SIZE's timing method.

Require the same advancement rule against its trained control and against the fresh SIGHT incumbent. Register these comparisons before opening any relevant scores. Reusing the incumbent games saves an estimated 23–28 T4-hours.

Run evaluation in dedicated evaluation capacity, respecting the existing restriction on training allocations.

## 4. My next research experiment

**Trade two playout turns for more independent worlds.**

The TERMINAL pilot measured the following improvements over a single turn on 2,473 decisions:

| Horizon | Estimated gain |
|---|---:|
| 6 turns | +11.35 [6.90, 15.73] |
| 8 turns | +10.78 [6.28, 15.32] |
| 16 turns | +11.27 [6.14, 16.31] |

Source: `docs/council/sessions/2026-12-16-deep/TERMINAL-PILOT.md:5–21`.

The pilot suggests little marginal information after six turns. Additional independent worlds could reduce mistaken choices caused by sampling uncertainty. The earlier negative result for more worlds used one-turn search.

Test **six turns, 80 worlds**, averaging the six values, everything else unchanged. First require that it fits the incumbent's mean thinking time on the same 200 recorded requests. If slower, close it. If it fits, use the fresh incumbent comparison above, 6,000 pairs, same advancement rule. Register before opening the shared incumbent scores.

My estimated gain is **0–0.7 points**, low confidence. This is a cheap secondary opportunity. TERAMATCH's searched confirmation takes priority.

## 5. Two things to fix tonight

- **SIZE still needs a full-disk contingency.** `safe.sh:12–20` protects the newest checkpoint and four snapshots, but `train.sh:49–55,107–111` still requires shared-disk publication and `final.sh:23–27` reads the resulting files there. Make a verified home-disk route for the cooldown, logs, final networks and completion markers before they become necessary. Budget remaining home space explicitly.
- **Update the harm test before another challenger qualifies.** `netv2_harm/run.sh:16–17` and `score.py:34` still pin the old blind incumbent. Use current SIGHT and corrected damage code throughout. Keep the 504-pair, 200k-iteration, −2.5-point rule.

Keep the current five concurrent battles with three workers while the observed reliability holds. At 152 battles/hour, a fresh 3,000-battle randomized trial costs approximately **20 hours**. That is now fast enough to make arena trials a routine final decision.

**Immediate order:** register the fresh comparisons, start dove01, queue dove02, secure the A40 handover, and protect SIZE's publication path. No additional blind training, COUNTER variants or 70M work.

I reviewed the repository read-only and opened no unfinished scores. Timing and expected gains are estimates. I have not verified deployed scripts, remaining filesystem capacity or current scheduler availability.

---

## Carried out

**12-30 00:05Z.** Checked first: every line of code it cites says what it claims (reference job ends at 750 shards; the finals ask for 20 cores each; the check for harm still pinned the blind network; G9P4 would have gone on after TERAMATCH; SIZE's cooldown needs the shared disk). The seeds were used nowhere before.

| Point | What was done |
|---|---|
| 1, 2: MAIN7085 | Registered before any game (`scripts/netv2_main7085/PREREG.md`). dove01 plays the incumbent until its job ends (no successor); dove02's next job (1605240) goes on with it, cools the new checkpoint and plays it. A waiter copies the first state at or above 7,085.69M. |
| 3: A40 | The outer script of job 1604277 is held: G9P4 cannot start. A step waits for TERAMATCH's verdict and starts the row of the table that applies (`follow.sh`). The successor 1604635 stays queued until TERAMATCH has ended cleanly. TERASEARCH is registered (`TERASEARCH.md`). |
| 4: six turns | Registered (`SIXTURNS.md`), after MAIN7085's games. |
| 5: SIZE | From the end of its main stage on, everything goes to the home disk (`scripts/netv2_size/home_end.sh`, armed on both machines); the finals read it there (new jobs 1605236, 1605237). Room: 6.7 of 11.7 GB used; still expected: Tera comparison 1.3, new opponents 0.6, SIZE 1.5, the matches 0.8. |
| 5: harm | `scripts/netv2_harm` uses SIGHT and the corrected damage code in both arms. |

One thing decided here because the text left it open: SIGHT's cooldown goes down to a tenth of the learning rate, not to zero; the challenger's is the same.
