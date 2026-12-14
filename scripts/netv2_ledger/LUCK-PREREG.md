# Can parallel universes remove the luck from a whole battle?

A battle's result carries about 42 points of noise around the win rate of its starting position. Backgammon and poker
score matches with a correction: at each chance event, subtract how lucky it was. Here the simulator supplies the
expectation. At every joint decision, fork 8 universes from the same state with fresh moves from both policies and fresh
dice, run them to the next joint decision, and average the critic there. The turn's luck is the critic's value in the
real next state minus that average. Given the state, the real turn and the universes are draws from the same
distribution, so the luck averages exactly zero for any critic, right or wrong.

```
  adjusted result  =  result  -  Σ ( V(real next state) - mean of V over 8 universes )
                                turns
```

**Design.** Live G9q checkpoint (4,970,029,052 decisions) in both seats, temperature 1. Seeds 8266110 to 8266113, 40 roots
each, starting at turns 1, 5, 10 and 15 in rotation, 8 playouts per root. Two critics: seat one's alone, and the mean of
both seats' (which between them see both hands). The main arm is both seats with 8 universes. Seed 8266100 is a smoke run and is excluded.

**Measure.** Within-root variance of the raw result over that of the adjusted result, averaged over roots, 4,000
bootstrap resamples of roots.

**Rule.** GO if the main ratio is at least 3 with a 95% lower bound of at least 2.5. STOP if the upper bound is below 2. PARTIAL
otherwise. VOID if more than 2% of playouts break. The mean luck must be consistent with zero, as a check on the code.

**What a GO buys.** A tool, not a stronger bot: unbiased judging of moves, networks and training signals at a third of the games or
fewer, before the forking cost is charged. It does not authorise a training run.
