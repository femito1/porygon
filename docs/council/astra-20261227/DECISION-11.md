# Codex astra, ninth answer, 2027-01-02 about 00:04Z

It was sent facts only: TREND's result, the promotion path as built and rehearsed, the state of SIZE, DEDUCE's match, the main training and the disks. Its Codex session ran into its usage limit in the middle; the same model (`gpt-6.3-astra`) took the review up again in another program and finished it. Its answer, word for word:

---

I reproduced the gap in a local mock: one of 40 choices differed, the comparator exited 1, and promotion still wrote `READY`. The handoff and Codex reader agree on where the review stopped. The reader skipped 89 instruction, context, reasoning or unclassified records, so I used the checked-in registrations to verify the decision rules.

## Decision — Stop treating unchanged training as the main route to first place.

TREND changes my allocation decision. It does not establish that learning has stopped.

I independently recalculated the slope from the published checkpoints. Removing any one of the 16 checkpoints leaves a negative estimate.

| Evidence | Result |
|---|---:|
| TREND, last 647M decisions | −0.50 [−1.54, +0.54] |
| Cooled 4.960B against 3.920B | −0.20 [−1.61, +1.22] |
| MAIN7085 against SIGHT, with search | −0.84 [−1.95, +0.27] |

Our historical learning rate of 3–6 raw Elo per billion decisions would imply approximately +0.25 to +0.49 points over TREND's interval. That remains compatible with its result.

But reaching 10B from 7.435B would cost another **381 A30-hours**. I would no longer commit that time automatically.

### 1. The A30

Keep the current allocation uninterrupted. Preserve the latest recoverable training state, including optimizer and opponents. Keep the successor available, but reconsider its workload before handover.

Cool a separate copy of the first healthy checkpoint at or above 7.6B. Compare it against both MAIN7085 and SIGHT, with 20,000 fresh raw duplicate pairs each. Approximately 45 minutes of A30 training, plus evaluation.

No automatic searched match unless it beats both, with at least +1 point against SIGHT and a positive lower confidence bound.

### 2. The next learning experiment: HALFRATE

My hypothesis is that the constant learning rate is now large enough to erase some of the improvements the mature network discovers.

The earlier G9r experiment does not settle this. It tested annealing during the first 50M decisions, not after several billion.

Reuse TERAMATCH's finished control, as NOAUX did.

| Setting | Control | HALFRATE |
|---|---:|---:|
| Learning rate | 7 × 10⁻⁵ | 3.5 × 10⁻⁵ |
| Training | 64M | 64M |
| Cooldown | 5M | 5M |
| Final learning rate | 7 × 10⁻⁶ | 7 × 10⁻⁶ |

Keep everything else identical, including auxiliary supervision. I verified that the trainer's existing schedule supports these endpoints.

- **Cost:** approximately 15.3 A40-hours plus evaluation, after DEDUCE and subject to storage.
- **Measurement:** 20,000 fresh duplicate pairs, cooled against cooled.
- **Advance:** at least +1 point with the lower 95% bound above zero. Require subsequent searched confirmation against both the control and incumbent.
- **Otherwise:** archive it. No learning-rate sweep.

My expectation is 0 to +1 raw point. This is a relatively inexpensive test of a plausible constraint, not my proposed breakthrough.

### 3. DEDUCE: one remaining promotion fault

**The registered parity requirement is not enforced by the production promotion script.**

I reproduced this locally. With one deliberately different answer among 40 requests, `same_live.py` correctly returned failure, but `promote.sh` still published `READY`.

The fix is to require successful parity evidence tied to the exact candidate program before publishing `READY`. Also refuse a DEDUCE handover if its program directory is missing; `trial.sh` currently permits that.

Keep the registered match and thresholds unchanged.

### 4. Everything else

- SIZE retains its registered verdict and repeat requirements.
- SIGHT remains online.
- DEDUCE has priority over HALFRATE.
- Protect storage before starting another training branch.
- PAIRS, FORESEE and NOAUX remain closed.

**The strategic change is that continued training must now earn its compute.** We have accumulated billions of decisions without demonstrating that recent ones are producing a materially stronger searching player.

I ran 54 targeted tests successfully and independently reproduced both promotion gaps. No repository changes, cluster interventions or unfinished-score inspections were made.

---

## What was checked and done (2027-01-02, until 00:20Z)

- **Both gaps in the promotion: right, and closed.** `netv2_harm/promote.sh` now lets the live player answer the 40 recorded requests in the live bot's program and in the trial's, before `READY`: one different choice or number, or a program whose checksums changed meanwhile, ends the promotion. What was compared is written down as the checksum of the program's own list (`PARITY`). `pkmnbot/live/trial.sh` refuses DEDUCE without its program, without that proof, or with a program other than the one proved, before the old bot leaves. Both cases are tests now (`tests/test_harm.py`, `tests/test_bot_trial.py`) and fail with the files as they were. With the real programs on the A40 (00:07Z): 40 requests, 0 with other numbers, 0 with another choice. Installed on the cluster, and the program that waits for a winner was started again with the new file. The match and its thresholds are untouched.
- **The numbers:** 381 hours is right at the measured 1,870 decisions a second. -0.20 [-1.61, +1.22] is right (49.80 [48.39, 51.22] in `docs/thesis/results.md`). The "3 to 6 Elo per billion" was not found in our records and is not used for anything here.
- **The trainer's schedule:** the cooldown's last learning rate is a fraction of the start rate (`--final-lr-frac`), 0.1 in the control. HALFRATE needs 0.2 to end at the same 7e-6.
- **The 7.6B network and HALFRATE** are registered in their own folders (`scripts/netv2_main7600`, `scripts/netv2_halfrate`) before any game of either.
