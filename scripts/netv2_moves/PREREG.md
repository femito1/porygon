# MOVES: what are the opponent's hidden moves worth to our search? Registration

Written 2026-12-30, before any game; fixed by the commit that adds this file. The question, the size and the rule are Codex astra's (docs/council/astra-20261227/DECISION-6.md, section 2).

## Question

Another author's gen 9 random-battle bot gained almost all of the benefit of knowing the opponent's sets from the moves, and about none from items and abilities (https://gist.github.com/MarkBrub/bb5ca050a56e822a97cab6b0ffd0fb72).
We have never finished that experiment: CEILING (`../netv2_ledger/CEILING-PREREG.md`) was parked on 2026-12-16 because a disguised Pokemon could borrow a real set. Would better guesses of hidden moves be worth building?

## The two searches, one network

- **Usual:** SIGHT, `7969697382c42b9d`, the network that plays on pkmn.bot, with the live search (64 worlds, eight turns, mean of the eight values, the opponent's replies mixed from two networks) and the corrected weight steps.
- **Told:** the same, but in every world it draws, each opposing Pokemon that has really been on the field has its real original moves (`--know moves`). Its item, ability, Tera type and stats are drawn as usual among the library's sets with exactly these moves that fit what was shown.

The told search **cheats**. It measures what knowledge is worth and never plays anybody outside this test. Pokemon that have not been seen, chance and future orders are not told; the network's view, its candidate moves, both players' real information and the number of worlds stay as they are. The opponent is told nothing.

What the moves say about the item belongs to the gain on purpose: whoever infers the moves learns that too.

**Not told, drawn as usual, and counted:** a Pokemon whose shape a disguised one wears now; a shape that only a disguised one has ever worn; a Pokemon whose shown moves do not fit its real ones (copied moves, Transform, moves used under its name by a disguised one);
a set whose moves (or moves with the shown Tera type) are not in the library.

**Checks before the first game** (`prepare.sh`): on random games, also of teams with Zoroark, Ditto and Mew, a told Pokemon has exactly its real moves, unseen ones are the same as in the usual world, our own view and requests are the same, a worn shape is not told (`check.js`); the usual search of this program
plays the same games as the program of MAIN7085; one small shard of each told arm runs through without an error (its scores are not looked at).

## What is played

2,400 duplicate pairs for each search: 1,200 against P3 (human-trained) and 1,200 against G9P4 at 3.290B, both searching four turns. 150 shards of 8 pairs for each opponent, seeds 8461000 to 8461149 (P3) and 8461500 to 8461649 (G9P4), used nowhere before; the same for both searches.
Played after the registered matches (MAIN7085 and TERASEARCH or SIXTURNS), on whatever evaluation card is free then. About 18 to 23 hours of a T4.

## Rule

D: told minus usual in points, paired by the teams, equal weight for the opponents, 95% interval. One score, when all 600 shards are there; no extension.

- **BUILD** if D is at least +2, its lower end is above 0, and both opponents' estimates are above 0: then better inference of the moves is built, with its own registration.
- **CLOSED** otherwise: this direction rests for now.

The standard error will be about 0.9. A true gain of +3.6 passes about 19 times in 20, one of exactly +2 half the time. BUILD is no forecast: honest inference gets a part of D. Earlier evidence points both ways: in a decision study (another network on both sides) the seen Pokemon's whole sets were worth +3.63 [0.76, 6.48]
points a game; guessing the team better in play, by another route, lost 2.95 [-5.41, -0.49] (`docs/council/sessions/2026-12-16-deep/INFORMED-RESULT.md`).

**2026-12-30 04:51Z, checks passed (dove01, before any game).** The usual search played the same 680 records as MAIN7085's program. 120 random games, 60 of them with Zoroark, Ditto or Mew on each side: nothing wrong; 6,666 living Pokemon told their moves, 107 Pokemon of drawn worlds left to the usual draw (disguises, borrowed moves, 13 without
a library set); all 1,440 generated sets have their moves in the library. In random play the usual world already has all four right in 66% (64% with disguises), and the moves raise the right guesses of a hidden item from 78% to 94% (83% to 96%): the told search learns items too, as intended. One small shard of each told arm ran through without an error; its scores were not looked at. 600 shards registered.
