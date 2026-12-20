# Does training against more kinds of opponents help, and with which mix?

Second version, 2026-12-20, rebuilt after Codex attacked the first. The exact rules are in PREREG.md.

## The answer in short

- **Deciding question:** if the bot trains against one kind of stranger, does it also get better against **another kind that this training did not add**? Beating the opponent it trained on proves nothing.
- **Stage 1 answers yes or no** by real training: three kinds of run, at least five seeds each.
- **The number of seeds is calculated from the spread we measure**, not from a spread we assume.
- **Stage 2 computes the mix**, only if stage 1 says yes. It trains several blends, fits a curve through the results and picks the best one.
- **Main limit:** we have two kinds of stranger. A yes is strong evidence for those two, not for every opponent in the arena.

## Today's opponents

In the training run we measured, 49% of games were against the bot itself, 32% against its 13 best older versions, 13% against recent versions, 4% against simple scripted bots, and 2.4% against a network trained on human games (P3).

## Stage 1: does variety help at all?

Every run starts from the same checkpoint and trains for 20 million decisions. Only the 13 slots of older versions change. Everything else stays the same, including P3.

| Run | The 13 slots hold | Judged against |
|---|---|---|
| Control | older versions, as today | both strangers |
| Human | P4, trained on human games | G9s |
| Scratch | G9s, trained from random weights | P4 |

This changes about 32% of games, the most these slots allow. A small change that shows nothing would leave us guessing whether more would have helped.

**The measurement.** Each stranger run is compared with the control on the stranger it did not train against:

```
         (Human - Control) vs G9s   +   (Scratch - Control) vs P4
    L = ──────────────────────────────────────────────────────────
                                 2
```

L is in percentage points of win rate. The three runs of one seed form a block on the same type of graphics card and play the same teams. Each new seed gets new teams.

**How many seeds.** Run five seeds first. Each seed gives one value of L, and s is the spread of those five values. Then

```
                    ⎡      (2.132 + 0.941)² · s²  ⎤
    n = max( 5 ,    ⎢      ─────────────────────  ⎥ )      rounded up, at most 16
                    ⎣               δ²            ⎦
```

This is Stein's two-stage method from 1945, made for an unknown spread. The factors 2.132 and 0.941 are the t values for a 5% false-yes rate and 80% power when the spread comes from five values. It assumes only that L varies in a roughly normal way between seeds.

**The smallest gain that matters, δ = 1 point.** Statistics cannot supply this number; it is a choice. I chose it because our main training gained 0.95 points against P4 between 2.0 and 5.0 billion decisions. A change worth less than that is not worth rebuilding the recipe for.

**The rule**, with M the average of L over all n seeds and h = 2.132 · s / √n:

- **YES** if M - h > 0
- **NO** if M + h < 1 (for this dose and length of training)
- **OPEN** otherwise

Both halves of L are also shown separately. A yes means that the gain carries over on average; "in both directions" needs each half to be above zero by itself. A yes does not count if either half is clearly negative, if the stranger runs clearly lose to the control head to head, or if they clearly do worse than it against G9P4, our only near-equal opponent.

**How often the rule is right** (20,000 simulated experiments per case, worst case shown):

| True spread between runs | Wrong YES when nothing helps | Finds a true 1-point gain | Average seeds |
|---|---|---|---|
| 0.30 | 5% | 100% | 5 |
| 0.47 | 5% | 97% | 5 |
| 0.70 | 5% | 88% | 8 |
| 1.03 | 5% | 74% | 12 |

Seven earlier networks suggest a spread of 0.47, but so few allow anything from 0.30 to 1.03. That is why it must be measured.

## Stage 2: compute the mix

Let x₁, x₂, x₃ be the shares of the 13 slots given to older versions, P4 and G9s, with x₁ + x₂ + x₃ = 1. Stage 1 already covers the three corners. Stage 2 adds the three half-and-half blends and the equal blend of all three, then fits the standard curve for mixtures (Scheffé, 1958):

```
    gain(x) = b₁x₁ + b₂x₂ + b₃x₃ + b₁₂x₁x₂ + b₁₃x₁x₃ + b₂₃x₂x₃
```

- The terms b₁₂, b₁₃ and b₂₃ show whether a blend beats its parts. That is what "diversity helps" means in numbers.
- The equal blend checks the curve. If the curve misses it, we use the best blend actually tested.
- The recipe is the blend with the highest **lower bound**, not the highest estimate, so luck is not rewarded.
- Blends contain both strangers, so they need a third judge: a new network, trained from scratch in a different way and sealed until then.
- The winner must then beat the control again with new seeds at 64 million decisions, and with the live search. PSBot and Foul Play are used only as outside checks, never for training.

## Cost

One run of this length took 4 h 52 min on an A40. Stage 1 starts with 15 runs, the work of about 73 A40-hours, plus matches. If the spread is large it can need up to 48 runs. Our allowance has room for two more free T4 cards; they are slower, so I will measure their speed first. Stage 2 adds at least 16 runs and only happens after a yes.

## What changed after the attack

| Fault in the first version | Now |
|---|---|
| Predicted training from a snapshot of the learning signal, which can even get the sign wrong | Real training runs decide |
| Could say "no" from that snapshot, missing skills that grow slowly | Removed |
| Computed a mix that no run would have tested | Every blend is trained, or lies on a checked curve |
| Assumed a spread of 0.47 | Measured, and it sets the number of seeds |
| A straight-line trend that ignored the middle amount | A curve through all blends |

I did not adopt Codex's own first step, one run per kind. With a spread of 0.47, a difference between two single runs is uncertain by about ±1.3 points, so it cannot decide a 1-point question.

## What could still be wrong

1. **The two kinds are not fully separate.** G9s once trained against a human-trained network, and our bot began as P3. "Never met" here means "not added by this training".
2. **Both strangers are weaker than the bot.** It beats them about 74 to 75% of the time. Lessons from them may not help against stronger players.
3. **20 million decisions is short.** A NO holds for that length only. Scores every 5 million decisions will show whether a gain is still growing.
4. **These choices are mine, not derived:** the 1-point threshold, the 20 million decisions, and changing only the 13 slots.
