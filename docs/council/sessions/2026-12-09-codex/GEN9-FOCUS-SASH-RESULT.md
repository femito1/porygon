# Gen 9 turn-one Focus Sash result

Using the same orders and simulator seed with and without the item's effect,
Focus Sash changed a turn-one faint into survival in **10 of 4,096 lead
positions (0.24%)**. The ordinary paired 95% interval was **0.09% to 0.40%**
across 2,048 original team pairs.

| Event | Count |
| --- | ---: |
| Leads holding Focus Sash | 71 |
| Focus Sash activations | 15 |
| Holder survived only with Sash | 10 |
| Holder used a move only with Sash | 10 |
| Opponent fainted only with Sash | 1 |
| Opponent fainted only without Sash | 0 |

The fixed chooser used public species, STAB, effectiveness, base power
and accuracy. This measures the item's reach for that chooser's attacks.
It supports deprioritizing a dedicated turn-one Sash rule. A broader
study can evaluate KO and retaliation forecasts across early positions,
including cases with chip damage, priority and switching. The measured
incidence is specific to this simulator build and choice policy, and does
not estimate a change in win rate.

The Sash and no-item smoke produced the expected survival and faint.
The full trial used the archive-identical benchmark build and all 2,048
registered simulator seeds. The [protocol](GEN9-FOCUS-SASH-PREREG.md) and
[paired records](evidence/gen9-focus-sash) are archived. Reproduce the
score with `python -m scripts.netv2_early_turn.score_focus_sash` and the
archived `turn1.jsonl.gz` path.
