# EVIDENCE: do the opponent's past choices tell us what it hides?

Written 2026-12-16, before any result. Our search draws the opponent's hidden sets from what has been shown; every drawn team counts the same, whatever the opponent has done. That is an assumption:
its choices carry no information. A team that would have made the observed choices unlikely should count less (Bayes). History was rejected before (K5, K6), but as a learned input, against our own and
scripted opponents, at narrow gates. This uses no training, and real opponents.

**Data.** Recorded arena games of our bot. Development: the 400 games already used for PERSONA. Test: all later games recorded with the one-turn search (about 1,100), looked at once. No game is used to train
anything. The only fitted number is lambda.

**Method** (`evidence.py`). At the 4th, 12th, 20th ... move request with a visible answer, 64 teams are drawn as in the search. Each is put back into every earlier request of that game; the probability of the order the
opponent then gave is the mean of our network and the human-trained P4, both at temperature 1 (the PERSONA mixture), with 5% uniform. Weight of a team = exp(lambda x sum of the logs). lambda = 0 is the
present search. lambda below 1 because the networks are only a model of the opponent and errors add up over a game.

**Measures**, relative change of log loss against lambda = 0, bootstrap over games:
1. the opponent's next order;
2. (first version, see the amendment) its sets: moves, items, abilities and Tera types of already seen Pokemon that were revealed later (only what was revealed can be scored; 2% for a miss).
Also shown without a rule: species of Pokemon revealed later, and each opponent alone.

**Choice of lambda**: on the development games, of .1 .2 .35 .5 .75 1, the one with the best sum of the two relative changes.

## Amended 2026-12-16 18:00Z, after the development games and Codex's review (audits/R49-free-evidence.md), before any test or control game was processed

**Development** (310 of the 400 games, the run was stopped): lambda = **0.5**, frozen. Next order +2.45% [1.67, 3.19]; sets +4.62% [1.91, 7.21], of which moves +6.37%; species not seen yet -0.79%: no help.

**Changes**
- A team that does not fit what had been shown at the earlier request is refused there, no longer silently redrawn. An earlier request counts only if all teams could be put there (99.3% did, the others failed for all).
- Measure 2 is only the **moves** of already seen Pokemon that were revealed later. Items and abilities can be falsely labelled (Trick, Trace). It is a forecast of what will be shown, not of the whole set: a weighting that
  favours often-shown moves could gain here without knowing more. The control answers that.
- **Control with the truth**: 108 of our own recorded games against P4 (raw and searching), where the real sets are known: log loss over ALL real moves of seen Pokemon not shown yet, revealed later or not.

**Rule on the test games (about 1,089, lambda 0.5, looked at once)**; at least 98% of the lists complete and 95% of the earlier requests usable:
- GO: next order and later revealed moves both with lower bound above 0, at least one of them +1% or more, and the control's real moves with lower bound above 0. GO only means that the weights go into the search
  and games decide.
- KILL: both upper bounds below +1%.
- Added 18:30Z after a hostile review (audits/R50-hostile-round.md), still before any control or test game was looked at: in the control the two-sided loss over every move that some drawn set holds, held or not
  (`cand`), must also have its lower bound above 0. Real moves alone would not punish false hopes.
- otherwise OPEN.
Damage and turn order are not used here; they would come on top.
