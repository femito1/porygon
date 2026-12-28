# The check on the graphics card and the weight steps: Codex's decision, word for word (gpt-6.3-astra, 2026-12-28, 03:01Z)

Asked because its limit of 1e-5 on the logits had failed (2.0e-2) and the cause was an error in the old damage code (scripts/netv2_teramatch/PREREG.md, "Changed before any training").

**Decision 1 — accept a maximum GPU logit difference of 5 × 10⁻⁵, with stricter checks underneath.**

My original 10⁻⁵ limit for the entire network was too tight. It successfully exposed a real error, but it also catches ordinary floating-point differences amplified through the network.

Amend `gpucheck.py:55–77` before the rehearsal.

| Check | Required |
|---|---:|
| Upgraded versus original network, zero projection, same execution path | Bit-for-bit identical logits and values |
| Compiled versus plain damage features, including Tera | Maximum absolute difference ≤ 10⁻⁵ |
| Weight brackets against Showdown's rules | Zero errors |
| All existing GPU logit comparisons, including stacked opponents | Maximum absolute difference ≤ 5 × 10⁻⁵ |
| Non-finite numbers or compilation fallback | Zero |

Keep TF32 disabled for this validation. Keep the CPU audit unchanged. Repeat the GPU check on the original 4,000 decisions and another 4,000 with seed 9123192, fixed now. No further relaxation if either fails.

At temperature 0.5, even the new maximum logit tolerance bounds the change in any action's sampling probability to approximately 0.005 percentage points. The original observed 0.02 discrepancy remains 400 times over the limit.

**Decision 2 — merge the weight correction now and apply it throughout TERAMATCH.**

Use the proposed relative margin of 10⁻⁵ at both `damage.py:571,913`. I independently reproduced the following on CPU using the repository's 509-species table.

| Wrong brackets | Before | After |
|---|---:|---:|
| Low Kick / Grass Knot | 6 | 0 |
| Heavy Slam / Heat Crash | 692 | 0 |

The closest genuinely lower weight ratio lies 0.000381 below its boundary in relative terms, measured. That gives the margin a factor of 38 in safety. Showdown explicitly includes equality at these thresholds (`pokemon-showdown/data/moves.ts:7544–7556,8540–8551`).

Add this exhaustive regression test using integer hectograms as the independent reference.

I withdraw my earlier requirement to preserve these particular erroneous features. Apply the correction to both learners, every pool network, both EMA networks and both raw match players. There is still exactly one experimental difference between the arms. Both now start from SIGHT under corrected damage semantics.

**Rollout decisions**

| Work | Decision |
|---|---|
| TRIAL 3 | Finish unchanged. |
| SIZE | Freeze both trainings, look 1, finals and any registered repeat on their existing code. |
| SIGHT reference | Finish unchanged. |
| COUNTER | Keep its existing pinned code, including timing and confirmation. Its unchanged-control requirement depends on reproducing archived games exactly (`PREREG.md:21`). |
| TERAMATCH | Corrected code throughout. Amend registration, regenerate checksums, repeat the audit and rehearsal. |
| Main sighted training fork and subsequent new experiments | Corrected code from their first step. |
| Live bot | Corrected code at the first ordinary deployment after TRIAL 3, following a smoke test. Record the deployment boundary. Use it identically in every arm of the next arena trial. |

The repository's live search and raw fallback use plain damage, as does the raw match runner (`arena.py:170,345,380`, `deep.py:45`, `spd_h2h_tera.py:125–134`). CUDA training explicitly enables compilation (`train.py:1064–1067`). The correction therefore removes a genuine training-to-play inconsistency.

**Proceed with the corrected rehearsal immediately.** Document the failed original gate and the amendment before running it. The A40 start remains approved conditional on fresh READY.

I verified the CPU arithmetic and repository execution paths read-only. I have not inspected the deployed cluster copies or run CUDA. The actual arena strength gain from this correction is unknown.
