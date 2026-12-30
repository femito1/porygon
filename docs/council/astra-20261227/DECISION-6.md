# Decision 6: hidden moves first, then unusual starting positions

Asked 2026-12-30 03:25Z with the person's own words ("so just to confirm, we've extracted all useful info we could ... you're sure? are we on track to be best in the wrold. That's what we care about") and the facts of a full reading of other authors' public write-ups. Codex astra's answer of 03:27Z, word for word:

## My answer to you

**No, I cannot honestly say we have extracted everything useful. And I cannot yet say we are on track to become number one.**

We have a credible competitive bot. We have also found useful information that had previously been overlooked. But our current rate of improvement is insufficiently demonstrated.

| | Rating, measured December 30 |
|---|---:|
| First place | 1635.2 |
| MissingNoZero | 1620.2 |
| Us | 1527.9 |
| Gap to first | **107.3** |

Our last randomized arena comparison measured **+0.02 percentage points [−3.53, +3.58]**. It established no improvement.

Our historical training curves suggest approximately **3–6 raw Elo per additional billion decisions**. Even with the estimated faster trainer, that would be roughly 3–7 raw Elo per week, assuming the historical rate continues. How much survives search and transfers online is unknown.

Source: `docs/council/sessions/2026-12-16-deep/TRANSFER-RESULT.md:7–25`.

**We need a substantial improvement in how the bot plays or learns. Faster training alone is unlikely to close this gap quickly.**

## What the additional reading changed

I checked the public repository, the remaining rating article, additional technical gists and targeted searches across the 149 days of archived discussion.

The [MissingNo.Zero repository](https://github.com/nickgreenquist/missingno-zero) and [speed article](https://gist.github.com/nickgreenquist/b90fb5160161446d280f2760620dd392) contain useful engineering information. Their actual training implementation and complete learning recipe remain unpublished.

Three findings deserve action.

- **Hidden moves.** The [random-battle experiments](https://gist.github.com/MarkBrub/bb5ca050a56e822a97cab6b0ffd0fb72) report that knowing hidden moves accounts for almost all their benefit from knowing the opponent's sets. We have never completed the equivalent controlled experiment.
- **Combining networks.** A [published doubles experiment](https://gist.github.com/pkmnbotguy/bda896faf9c507367a824d99f170403b) reports +3.3 and +3.5 points from combining independently developed networks. Another [published investigation](https://gist.github.com/SamHamMan7/0565b984e152e001027706081e5d2fcf) found highly correlated errors and an inconclusive advantage after controlling for temperature. Our existing networks are closely related. I would defer this.
- **Training from intermediate positions.** This remains promising. The [published pilot](https://gist.github.com/SamHamMan7/573dfcb99d177ccf2970279ea2bbce62) also had 1,455 additional ordinary training updates and lacked a matched control. We should run a cleaner comparison ourselves.

I would stop open-ended reading now. We have enough actionable hypotheses to occupy the available hardware.

## Decision 6

### 1. Finish everything already running

Keep FAST qualification, continuous main training, TERAMATCH, MAIN7085, SIXTURNS, SIZE and their registered follow-ups unchanged. Keep the live bot operating.

No interruption, additional blind training, 70M campaign or rental.

### 2. Start preparing a hidden-moves experiment immediately

This is my next research priority.

Our earlier EVIDENCE experiment improved prediction of subsequently revealed moves by **6.53% [3.88, 8.85]** in log loss. INFORMED subsequently lost **2.95 points** in actual games. It changed whole-team sampling and weighting together.

The experiment that would establish how much hidden moves actually matter was shelved because of a simulator bug.

Sources: `EVIDENCE-RESULT.md:5–15`, `INFORMED-RESULT.md:5–15` in the December 16 council folder, and `scripts/netv2_ledger/CEILING-PREREG.md:26`.

**Register the following before playing.**

- Control is the corrected SIGHT network and current search.
- Treatment gives only our simulated worlds the true original moves of opposing Pokémon already genuinely seen. Draw everything else normally, conditioned on those moves and public information. Keep the network's observations, root menu, opponent and search budget unchanged.
- Never expose unseen Pokémon, future randomness or privileged information to either real player. This is strictly an offline diagnostic.
- Repair and test Illusion, copied moves, transformed Pokémon and inconsistent set-library entries first. `worlds.js:77–92,169–179` and `audits/R49-free-evidence.md:5` identify the dangers. Record coverage and ordinary-sampling fallbacks.
- Play **2,400 fresh duplicate pairs per arm**, equally divided between searching P3 and G9P4. Same seeds across arms. One paired score with a 95% interval.

Estimated cost is **18–23 T4-hours**. Run on the first dedicated evaluation capacity available after the registered matches.

**Proceed to building better move inference only if the gain reaches +2 points, its lower confidence bound exceeds zero, and both opponents' estimates are positive.** Otherwise close this direction for now.

A positive result would establish useful headroom. An attainable improvement could be much smaller.

### 3. Make training from unusual positions the next learning experiment

Our own analysis attributed **5.6 of 5.9 points** of excess value shortfall to turns nine onward (`scripts/netv2_arena/WHERE-RESULT.md:7–16`). That was exploratory and used an older network.

First repeat that analysis on completed games of the current bot, with a current self-play control. Use aggregate results only. If the late-game discrepancy persists, prepare a matched training comparison involving more varied starting positions generated exclusively through our own self-play.

Use the existing TERAMATCH comparison machinery, equal training time, identical cooldowns and a searched confirmation. I would budget another 64M-decision comparison before considering adoption. My expected gain is **0–1.5 raw points**, low confidence.

No new training fork until the current architectural results arrive.

### 4. Protect the main run

I found a concrete numerical vulnerability from the additional reading. Production `2e03cc6:src/porygon/v2/train.py:278–279` exponentiates the PPO log-ratio before clipping. Float32 overflows around 89, and infinity multiplied by zero produces NaN.

Add an extreme-ratio regression test, protect the exponential, count exceptional ratios, and reject nonfinite gradients before optimizer updates. Prepare this for the next ordinary code change. There is no evidence it has damaged our run and no justification for another restart today.

## What would convince me we are on track?

I want a sustained narrowing of the rating gap, supported by randomized arena comparisons against the preceding incumbent. At the measured 152 battles per hour, a 3,000-battle promotion trial takes approximately 20 hours.

**My first meaningful milestone is getting within 50 rating points of first place and demonstrating that our improvements survive online.** That would change my confidence substantially.

The objective remains first place. I would judge research by how quickly it produces stronger online challengers.

I reviewed the available material read-only and opened no unfinished scores. I did not exhaustively read every archived message or independently reproduce other authors' experiments. Their unpublished methods and our future rate of improvement remain unknown.

## What was done with it

- **Claims checked against the repository:** the arena trial (+0.02 [-3.53, +3.58]), the pace of training (3.0 to 6.0 Elo a billion decisions against the three outside opponents between 2.0 and 5.0 billion), EVIDENCE (+6.53%), INFORMED (-2.95), the parked CEILING, the 5.6 of 5.9 points after turn 8, and the overflow in `ppo_losses`: all as stated.
- **1.** Nothing that runs was touched.
- **2.** Registered as `scripts/netv2_moves/PREREG.md`, before any game: `--know moves` in the search, the disguise that parked CEILING corrected (a shape that a disguised Pokemon wears now is not told), a check on random games also with Zoroark, Ditto and Mew, the scorer. In the queue after MAIN7085 and TERASEARCH or SIXTURNS (`netv2_main7085/follow.sh`).
- **3.** The repeated analysis comes first; no new training fork before the results on architecture.
- **4.** The ratio is limited at e^20 (far outside the clip range, ordinary updates are bit-identical), such samples are counted, a step without a finite gradient is left out and counted, and five updates without any finite step stop the training. Ported to the code that now trains as `scripts/netv2_sighted/numerics-2e03cc6.patch`, tested, not installed: it goes in with the next ordinary change of code.
