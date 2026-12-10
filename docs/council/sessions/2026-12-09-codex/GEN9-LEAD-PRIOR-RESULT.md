# Gen 9 lead set prior result

The existing search prior that conditions on lead assignment passed the
[calibration gate](GEN9-LEAD-PRIOR-PREREG.md) on 4,096 newly generated teams.
All leads had library support. Relative to the unconditional v2 set prior,
joint log loss fell by 0.0337 nats (95% interval 0.0269 to 0.0404) and
multiclass item Brier loss fell by 0.0152 (0.0110 to 0.0194). Both methods
used the lead's species to select possible sets.

An exploratory breakdown attributes about 80% of the item Brier reduction
to Focus Sash and Heavy-Duty Boots. In 4,096 directional comparisons of
paired leads, the prior flipped the favored faster Pokémon 13 times and
was correct on six. The move-order Brier reduction was effectively zero.
This calculation uses equal priority, neutral stats and Choice Scarf.
Actual speed mechanics, move selection and terminal outcomes were outside
the calculation.

This prioritizes a first-turn KO and survival test around Focus Sash. Use
actual simulator continuations on first-person positions where a plausible
Sash changes the decision to attack or switch. Heavy-Duty Boots is a
separate hypothesis for hazard and switch decisions. No changes to the
policy or search weights were made.

The result and [evidence](evidence/gen9-lead-prior) use generator seed set
`8264864` and the simulator archive pinned in the PSBot protocol. Run
`scripts/score_gen9_lead_prior.py` and `scripts/score_gen9_lead_threat.py`
with `PYTHONPATH=src:.` and the archived `teams.jsonl.gz` to reproduce the
registered and exploratory results respectively.
