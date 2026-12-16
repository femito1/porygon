# TRANSFER: does more self-play still make us better against players that are not us?

Registered 2026-12-16 before any scored game, after Codex's attack on the draft (`docs/council/sessions/2026-12-16-deep/audits/R55-transfer.md`). Seen before: a speed trial of 1,024 pairs, another seed, in which 4.960
beat 0.605 by 58.0%, and 64-pair cells that were not read beyond that cell.
From 2.0 to 5.0 billion decisions the cooled G9q network gained 2.7 points against its older self and 0.2 (+-4) raw points against Foul Play. Is what late self-play teaches general, or is it how to beat our own family?

**Games.** Raw networks, temperature 0.5, in-process Gen 9 simulator (`scripts/wsp/spd_h2h.py`, source and simulator of CD4955), 12,288 mirrored pairs per cell, seed 8270217 for all, so that every cell meets the same teams.
No early looks. G9q cooled at 0.605, 2.035 and 4.960 billion decisions, each against
- `P4`: imitation of human players, no self-play; not in G9q's pool (its relative P3 is, and G9q began as P3);
- `G9s`: started from random weights, 75 million decisions, its pool held the human clone P1; not in G9q's pool;
- `G9P4`: another full run of G9q's recipe, begun as P4, 3.085 billion decisions, uncooled; not in G9q's pool.
Mirror: 2.035 against 0.605 and 4.960 against 2.035, each half in either seat order.

**Measure.** Elo, e(s) = 400 log10(s / (1 - s)). Late: from 2.035 to 4.960. Early: from 0.605 to 2.035. For opponent o: D = gain against o - half the mirror gain of the same period. If strength were one number, D would be
half the mirror gain. 95% bootstrap over the pairs, one resample for all cells.
1. *Can this opponent show progress at all?* It counts only if the lower end of its early D is above 0. This guards against games that no skill can turn.
2. Late D, the mean over those of P4 and G9s that count:
- upper end below 0: FAMILY-SPECIFIC. Register a training fork from G9q with opponents of other families, equal compute, G9q itself as the control, judged on outsiders in neither pool.
- lower end above 0: GENERAL. More varied opponents are not the obvious cure for the plateau; no fork on this ground.
- otherwise, or if neither counts: OPEN.
`G9P4` is reported beside it: a near-peer, but of the same recipe, so the least different kind of player.

**Power.** In 24 made-up worlds of 8,192 pairs (late mirror gain 19 Elo, carried over fully or not at all) the scorer never gave the wrong answer and was undecided in 7; the size was then raised by half.

**Limits.** P4 and G9s are weaker than the networks tested; a strong outsider may be another matter. One cooled network per age. The half is a convention.
