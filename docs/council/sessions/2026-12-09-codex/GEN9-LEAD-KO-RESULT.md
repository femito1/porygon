# Gen 9 lead knockout forecasts

Averaging compatible opposing sets passed the registered calibration gate
on 512 fresh controlled lead matchups. Relative to simulating the modal
opposing set, the mixture reduced Brier loss in the following comparisons.

| Forecast | Brier reduction | Ordinary 95% interval |
| --- | ---: | ---: |
| Either event, averaged | 0.00694 | 0.00188 to 0.01200 |
| Focal lead faints | 0.01557 | 0.00596 to 0.02518 |
| Opposing lead faints | −0.00169 | −0.00458 to 0.00120 |

All 512 matchups retained at least one compatible candidate. Mixing sets
moved at least one of the two probabilities by 20 points or more in
52 matchups. Using lead-conditioned weights added a secondary mean
reduction of 0.00005, with an interval of −0.00031 to +0.00041.

The useful change in this assay was forecasting the focal lead's risk of
fainting during the exchange. The comparison uses a coherent modal set as
the baseline. It models only the first turn of a lead-only duel under a
fixed attack heuristic. The eight predictive and eight outcome rolls
introduce Monte Carlo noise and the set frequency library reflects the
pinned simulator build. Hydrogen Low reviewed these scope caveats.

After the attack-choice incident, we checked the 512 forecast matchups
for candidates that matched the public transcript but changed the focal
move IDs in its request or the ID at its chosen move slot. The check found
zero such matchups.

[Registered design](GEN9-LEAD-KO-PREREG.md) · [Raw evidence](evidence/gen9-lead-ko)

Reproduce the score with
`python -m scripts.netv2_early_turn.score_lead_ko_forecast` and the archived
`forecasts.jsonl.gz` path.
