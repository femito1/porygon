# Neither uncooled live snapshot passed the screen

| Uncooled candidate | Score against cooled G9q 2.035B | 95% interval | 97.5% interval |
|---|---:|---:|---:|
| G9q 4.920B | 49.27% | 47.28% to 51.26% | 46.99% to 51.55% |
| G9P4 2.800B | 48.83% | 46.83% to 50.83% | 46.54% to 51.12% |

Each row has 1,024 mirrored pairs (2,048 games). The gate needed at least
52% with a 97.5% lower bound above 50%. Neither candidate merits an external
trial as it stands. Early losses (before turn 25) did not differ from the
reference in either panel.

**This does not show that training has stopped helping.** The candidates
are at the full learning rate and the reference had a 5M-step cooldown.
Cooling alone adds strength, which is why this project compares cooled
networks with cooled networks. The last such comparison, cooled 3.920B
against cooled 2.035B, gave 53.18% (51.07% to 55.26%). The next test cools
the current G9q before comparing it.

[Protocol](CURRENT-CHECKPOINT-SCREEN-20261214.md) · [Records](evidence/current-checkpoints)
