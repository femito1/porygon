# Forecasting when Foul Play will take away a move

On 48 previously archived games against fixed-budget Foul Play,
the first-person threat score ranked direct knockouts before a
selected move with **AUC 0.921**. Ranking by lower active HP gave
**0.770**. The difference was **+0.150** with a paired bootstrap
95% interval of **+0.059 to +0.232** across 24 mirrored team pairs.

At the fixed 0.75 threshold, the score flagged 41 of 554 accepted
ordinary moves and caught 25 of 34 knockout events. In the subset
at or below 35% active HP, it caught all 12 observed events and
flagged five other decisions. That subset contained 70 orders and
has a small event count.

The score uses the largest estimated KO-roll fraction times hit
chance and action-order probability over attacks with public-belief
move presence at least 0.5. The selected focal move determines the
priority comparison. The archived opposing order, damage and
winner are used only to label and audit outcomes. All 554 focal
moves mapped to the legal menu. Two runs reproduced the forecast
rows exactly.

This is a retrospective ranking result. It supports checking the
forecast on a fresh Foul Play sample. The benefit of switching or
staying requires a terminal comparison with paired interventions.

[Accepted orders and exact replays](evidence/early-fp-knockouts)
· [Forecast records and summary](evidence/early-fp-threat-discovery)
· [Fresh replication protocol](../../../../scripts/netv2_early_turn/FOUL-PLAY-KO-FORECAST-PREREG.md)
