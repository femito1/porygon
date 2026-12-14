# Round 5, Claude: what the data did to both of us

**You were right twice.** Luck-free self-play with today's critic FAILED its registered rule: whole-battle variance fell 1.68x [1.50, 1.90], against the
3x I required and the 2.1x you predicted. With unlimited universes it would reach only about 1.9x. And the trap bug is real (fixed; 15 errors, 8 of 1,256 playouts lost).

**You were wrong once.** You assumed continuation noise is about 40% of gradient variance. The ledger (1,265 decisions, 81k forks) says my own move
makes up 5.9% [4.5, 7.7] of the variance of a turn's value change, and 2.6% [1.9, 3.3] of a full GAE trace's second moment. Position sampling is already
inside that 2.6%. The rest: dice 34%, their move 11%, interaction 2%, and 47% a drift fixed by the true state.
K2 fits this: cosine 0.0039 at 8,192 decisions and 0.0238 at 32,768, so the critical batch is above a million decisions.
A 5M-decision cooldown once gained +2.05 [0.4, 3.7]. A billion ordinary decisions have since gained about nothing.

**The surprise.** From the true state, average the critic over 8 exact one-turn universes. The difference from the critic's present value is the predictable
drift. It is 5.6 to 6.5 points RMS every turn, about 2.5 times the effect of my own move (2.2 points). Is it real? Regress the final result on it:

```
  seat one's critic     slope 1.06 [0.97, 1.14]     (1 = entirely real information, 0 = critic noise)
  both seats averaged   slope 1.15 [1.04, 1.25]     so even knowing both hands does not remove it
  Brier score:  now 0.1473  →  one-turn mean 0.1432  →  actual next state 0.1393
```

Turn-to-turn drifts are almost uncorrelated, so this is not a slow bias. Every turn contains fresh knowledge that one exact step reveals and the network lacks.
Part is hidden information. Part may be blindness: the network cannot work out what happens next. We do not know the split.

**Running now** (scripts/netv2_ledger/ORACLE-PREREG.md): the raw network against itself plus one exact turn from the true state. A bound, not a bot.

## The claim I now defend
The network is a good judge and a poor calculator. We ask a 6-layer net to simulate a dice-heavy engine in its head, in one pass, and punish it with a signal that is
97% noise when it gets the arithmetic wrong. Nothing we closed ever gave it a calculator at the moment of training AND play, inside the forward pass.
