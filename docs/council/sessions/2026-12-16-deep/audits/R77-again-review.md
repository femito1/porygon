# R77 · AGAIN final review before the full run

AGAIN measures whether searching the bot's next simulated decision changes which move it should play now. The review found three ways the draft could give the wrong verdict, plus gaps in run validation.

| Finding | Resolution |
|---|---|
| Rounding the shrink factor to 0.01 could turn a GO into a DROP. | Use the exact fitted factor in each bootstrap draw. Break ties by Q1, then by the original move order. The regression fixture has a gain of +0.635 hundredths of a win per decision at the exact factor. |
| Selectively losing 2% of correction worlds could turn a DROP into a GO. | For each bootstrap draw, fill the missing judging worlds with the least and most favourable possible scores for the observed picks. The reproduced case has an apparent lower bound above +0.27 and falls to OPEN under the registered bounds. |
| A failed inner search silently reused the network's draw. | Keep and report that fallback as part of the policy, matching live search. A DROP applies to this policy, including its fallbacks. |
| The loss check omitted Q1 and Q2, and the sample check omitted games with no position. | Count loss in all four batches. Reject deadline-truncated root scores. Count every registered game toward the 5% failure limit. |
| A truncated or mixed run could pass a count-only check. | Pin the four workers, each game's assignment, both models and the runtime inputs. Each worker writes one row per game and resumes from a complete row after interruption. The scorer verifies every assignment before computing a score. |
| Two recorded positions could share a 32-bit seed. | Key the random draws by the registered game index, and by decision index where used. |

The missing-world sensitivity check bounds the evaluation of the observed picks. It cannot recover a move eliminated from the finalist set by missing choosing worlds or assess failed games. The shared battle seed also cannot force identical random events when two actions consume different numbers of random draws.

The first four-worker timing run hit its Slurm memory cap. With a 30 GB cap, the repeat finished all 12 trial positions in 527 seconds and sampled a peak of about 18 GiB of summed process RSS. That supports 1,250 games in about 15 hours on the A16. The stated power estimate is approximate and depends on the realised variance.
