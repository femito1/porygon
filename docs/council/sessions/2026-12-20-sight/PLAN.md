# The big bet: our gen 9 network plays Tera blind

Status, 2026-12-20: **training since 01:59 UTC.** Codex checked the plan first and said: go, with changes. I checked its points in the code and changed the design. The main run was not touched.

## The finding

In gen 9 every Pokémon has a hidden Tera type. You always know your own. **Our network does not.** Its input for our own Tera type stays empty until after that Pokémon has Terastallized, so it decides whether to Tera without being told what it will turn into.

| network | decisions trained | sees its own Tera types |
|---|---|---|
| playing online now | 4.96 billion | no |
| main training line | 5.39 billion | no |
| small test copy from November | 2.245 billion, the last 35 million with sight | yes |

Codex confirmed it from end to end: the battle tracker, the input, the damage numbers and the network are all blind to it. In its count, 60% of the Pokémon in our team library could have more than one Tera type. Always guessing the most common type would be right 67% of the time.

## What Codex corrected

**The online gain may be smaller than the network's gain.** Our live search plays each move out in a simulator, and the simulator does know our real Tera types. I confirmed this in the code. So the search already repairs part of the blindness. The network still chooses blind inside those games.

**My gen 4 comparison proves less than I said.** Our gap to MissingNo.Zero is 1.8 points in gen 4, which has no Tera, and 10.4 in gen 9. The arithmetic holds. But our gen 4 and gen 9 networks were trained in different ways, and so were theirs. It is a hint, not evidence that Tera is the cause.

**My Tera number was about something else.** The "+3.3 hundredths of a win" for Tera moves came from positions where the network hardly considered them. It does not measure what seeing the type is worth.

**My test was too small.** With 4,000 pairs of games we would probably have missed a gain of half a point. It is now 40,000.

## Why it is still the right bet

- It is a real error in the input, not a tuning idea. The network is missing a fact that every human player has.
- The main run has stopped improving: one billion more decisions scored 49.8% against the older version.
- November's test of sight gave 50.65% [49.65, 51.65] after only 35 million decisions. That neither shows a gain nor rules one out.

**I still can't give an honest forecast in points.** It could be almost nothing.

## The test

A copy of the main run continues with the Tera types switched on, on the spare graphics card. It is compared with networks that started from the same checkpoint and stayed blind. That is fairer than my first plan, which compared it with its own frozen parent: now both sides get the same extra training.

| step | sighted copy has trained | compared with | when | what it can decide |
|---|---|---|---|---|
| 1 | 64 million more | blind copy, 64 million more | night of 12-20 to 12-21 | stop only |
| 2 | 300 million more | main run, 300 million more | about 12-24 | yes or no |

- **Step 1** stops the test if even the optimistic end of the result is below 50.5%. It cannot declare success.
- **Step 2 is a yes** if the cautious end is above 50.5% against the blind network, and the sighted one also does better than the blind one against our human-trained network.
- Two blind copies from the same start also play each other. That shows how much two runs differ by luck alone. If it is more than half a point, the bar goes up.

**A yes does not put it online yet.** Because the search already knows the types, the sighted network must first win inside the search, against Foul Play and the human-trained network.

## What it costs

The training of the human-style network (G9P4) is paused on that card until this ends. Its state is saved. The live bot runs on the same machine and keeps playing.

## If the answer is no

Then adding sight to an already trained network is not enough. The remaining option would be a fresh network with every missing input fixed at once. Codex confirmed more of them: the last move and whether it worked, who moved first, a pending Wish or Future Sight, gender, and how long Gravity has been up. At today's speed that takes about five weeks, so it would need a faster trainer first.

The exact rule is in `scripts/netv2_sight/PREREG.md`, fixed before the first training step.
