# Check full battles after compacting historical snapshots

Use 128 new mirror pairs for each of the three historical G9q
checkpoints from the storage probe. Use seeds 8264921, 8264922,
and 8264923 in ascending checkpoint order. The cooled 2.035B
G9q network is focal. Both players use temperature 0.5. The
opponent plays once with the saved original weights and once
with weights stored as FP16 and restored into its normal
float32 network. The initial teams, simulator seed and each
player's policy-randomness stream are shared within the
comparison. Play each game to its normal end.

Report the paired difference in focal terminal score between
packed and original opponents. Use the 384 independent team
pairs for the pooled ordinary 95% interval, with each snapshot
represented equally. If every sampled pair difference is zero,
report the exact one-sided 95% upper bound on the fraction of
nonzero pair differences as a conservative absolute effect
bound. Report counts of changed winners and scores per
checkpoint. Advance to an operational timing check if the
pooled interval lies within ±1 percentage point.

The separate smoke runs eight pairs at seed 8264920 and checks
exact equality of two repeated original-policy passes. Exclude
it from the primary. This tests how a storage conversion
changes the sampled battles under frozen policies.

[Storage and observation results](SNAPSHOT-STORAGE-RESULT.md)
