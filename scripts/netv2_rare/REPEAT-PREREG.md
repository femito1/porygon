# RARE, trained a second time with another seed (fixed 2026-12-20, before its first training step)

The first network with rare-move lessons scored 75.52 against P4; seven blind networks average 73.48 (sd 0.47). There is one training run with lessons, and six of the blind networks share one run. Does the gain come back?

**Training** (`run_repeat.sh`): the `rare` arm of `run_fork.sh` again. Same start S (5,385,020,676 steps, sha 90743d7f), lessons, weight C = 0.01424, code, recipe, pinned pool and length (64M decisions). **Changed: the seed, 9121802 instead of 9121801** (games, sampling and the split of held-out lessons), and the card: A16 instead of A40. Only to fit its 16 GB, 160 instead of 512 pool networks stay on the card and 400 instead of 200 in memory; that decides where a network is stored, not which one plays.
No new blind arm: the seven blind networks are the comparison.

**Endpoint.** final_model.pt at S + 64M (within one rollout), trainer ended cleanly, no guard trip. If the allocation ends first, the run may be resumed once from its own saved state, and that is reported. A guard trip is a failure of the method, not bad luck: NOT REPEATED.

**Games.** Against P4, the primary test's code, 20,000 pairs, teams and seed (121820). Scored once, when complete. More than 1% void games: no verdict, replay on new seeds together with the blind networks.

**Rule**, with the blind networks' mean 73.48 and bound 74.70 (mean + 2.62 sd):
- **REPEATED**: score above 74.70, which is also at least +1 over the mean.
- **NOT REPEATED**: score below 74.10 (the middle between the blind mean and that bound). Then the first result is treated as luck and the lessons are dropped.
- in between: OPEN; a third seed decides, nothing goes online on this.

REPEATED means that lessons help raw networks of this recipe against P4. Whether the bot with search gets better is another test, and it alone decides what goes online.
Also reported, no rule: the mean of the two runs minus the blind mean; the second network directly against the first; the held-out lessons.

**Changed 2026-12-20 ~15:20Z, after a crash and before any score.** The first start (14:36Z) ran out of card memory at 14:45Z, at its first gradient measurement, 166,000 decisions in (0.3% of the length). No guard tripped, no game against P4 was played.
- `--grad-ratio-every 0` instead of 10: the trainer's measurement of gradient noise and of the held-out lessons, every tenth update, held two batches on the card. It is only logged and no guard reads it. It also draws random numbers, so the games that follow differ, as with another seed. The held-out lessons are measured on the final network instead.
- 96 instead of 160 pool networks on the card, 464 instead of 400 in memory: storage only.
- The run starts again from S with the same seed, not from the crashed state, so the one permitted resume is still unused. The crashed files are kept in `crash-1/` and not used.

Corrections after Codex's review the same day, no change to the rule: the split of held-out lessons does not depend on the seed (it follows from the game's id), only their sampling does. The number of networks on the card also limits how many are computed together, so rounding can differ, not only storage. The script itself does not limit the number of resumes; that is kept by hand. The seven blind networks share most of their history, so 74.70 is a working threshold, not an exact probability, and one score below 74.10 would not prove that the first gain was luck.
