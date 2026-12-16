# DEEP: does a search that plays both sides forward with the full network beat our one-turn search?

Registered 2026-12-15, before any counted game. Code: `deep.py`, `host.js` (op `world`), `mirror.js`.

**Why.** On pkmn.bot our bot (cooled 4.960B + one-turn search) is at 60-90 after 150 games, and 9-34 against the top bot. One-turn search trusts the critic after
one turn, draws the opponent's reply from a small auxiliary head, and draws replacements for fainted opposing Pokemon at random. More worlds did not
help (WORLDS), nor did a critic refit on search games (VALUEFIT2). Two earlier facts point at depth and at the opponent model: at a turn-5 decision, choosing by 12
full playouts gained +2.7 points [0.5, 4.9] where one-turn search gained +0.2; and replacing the true opposing policy by the auxiliary head cost 6.6 points [1.1, 12.0].
Both used the true hidden teams, so they are hints and not forecasts.

**What is new.** Each sampled world is a complete battle. The opponent has its own view of it, rebuilt from our message stream and its sampled team, and is played
by the same network. Both sides are played on for `depth` turns by the network at temperature 0.5. Our critic, or the end of the battle, scores the end point. Nothing the player
has not seen enters: the world is built from its own stream (op `isave`, importer.js), as in the bot that plays online.

**Network.** Cooled 4.960B (sha256 363404a1…), the one that plays on pkmn.bot, on both sides of every match. The opponent in all arms is this network without search.

**Arms.** Same teams, seats swapped, same random numbers for the raw moves. All keep tau 0.01 and the menu of moves with at least 1% at temperature 0.5.
| arm | search |
|---|---|
| BASE | `honest.py --import`: the one-turn search now online, 16 worlds |
| D1 | `deep.py`, 64 worlds, 1 turn (only the opponent model and the number of worlds change) |
| D4 | 64 worlds, 4 turns, critic at the last one |
| D4R | as D4, and the replacement for a fainted Pokemon is searched too (after a pivot move the raw network still chooses) |
| D8 | 64 worlds, 8 turns, mean of the critic over the 8 |

**Screen.** 64 shards x 10 pairs = 640 pairs per arm, seeds 8268000 + k. It picks one arm: the highest score among D1, D4, D4R and D8, on the pairs complete in every arm. If none is above BASE, or the best is
less than 1 point above it, DEEP stops and is reported as "no sign of a gain" with its interval. The screen's numbers are not evidence of strength: the winner is picked by
them, so its own score is biased upward.

**Confirmation.** The picked arm and BASE, 3,000 new pairs each, seeds 8268100 + k, one look at the end.
- **ADOPT** if the paired difference to BASE has a 95% lower bound above 0. The bot online then gets it, after its own timing and parity tests.
- **SHELVE** if the upper bound is below +1.5. **OPEN** otherwise.
Expected half-width about 1.2 points. A win against our own raw network does not prove a gain against other bots: before any claim about strength, the picked arm also plays Foul
Play (fixed 200k, the FPHONEST setting), and pkmn.bot gives the outside view.

**What the arms are.** Whole packages: D1 also differs from BASE in how opposing replacements are chosen, in the number of worlds and in what happens when a world
fails. So the screen says which package to take on, not why it is better. The 1-point rule is a compute gate (the screen's half-width is about 2.6).

**Failed worlds.** A switch that a world forbids (a trap) is played as it would be: refused, then the network chooses again. Worlds that cannot be built (our own active
Illusion user, an Illusion user seen and alive, effects the importer does not know) are counted by reason in each shard's end record; without half of the worlds the raw network chooses.

**Completeness.** A shard counts if it has its own seed, network hash and registered settings, an end record and each game once per seat. Errors and roots without a search (under half of the worlds playable in every
candidate) are reported. At least 98% of the pairs must be there in both arms, else no verdict. A shard that fails is repeated once with the same seed.

**Smoke, excluded:** seeds 999001 to 999029 and 999101 to 999123.

**Audit.** Codex R38 (before launch) found that a refused choice could count as an extra turn, that dropping trapped worlds favoured switches, and that the importer
could give a broken Illusion its disguise back. All three were fixed before any counted game. R39 found that delayed effects (Healing Wish, Wish, Future Sight)
were missing from rebuilt battles, that a transformed active crashed the fork, and three holes in the scorer. Fixed: delayed effects are rebuilt, transformed actives are refused, and
every shard is checked against the settings registered for its name. BASE keeps the importer of the search that is online.
The third look found a Wish that expired unseen and a replacement searched one turn short (it now gets 4 full turns after the replacement): both fixed.

## Screen result and the confirmation as it is run (written 2026-12-16 01:30Z, after the screen, before any confirmation game)

Screen, all 640 pairs complete in all arms, against the raw network: BASE 56.25, D1 61.09 (+4.84 [1.80, 7.89]), D4 65.78 (+9.53 [6.49, 12.58]), D4R 66.33 (+10.08 [6.96, 13.20]), D8 66.56 (+10.31 [7.39, 13.23]). **D8 is picked.**

Two changes to the plan above:
1. The confirmed arm is **D8F**: D8 with its worlds played in the Rust simulator (`--fast`, rust/pikanode), because that is what would go online. At the same 136 positions (16 worlds, 4 turns: 73; 32 worlds, 8 turns: 63) both
   simulators gave the same numbers. Both arms run on the current code, with the importer faults found during the screen fixed (a Wish whose user left, partial trapping, No Retreat, traps that outlive the trapper).
2. **1,000 pairs per arm instead of 3,000**, seeds 8268100 + k, 100 shards. 3,000 were meant for a gain of 2 points; at 1,000 the half-width is about 2.4 and half of the screen's gain would still be found. The rules stay.

**The known weak point.** In these games the opponent is the very network that the search uses to predict it. The gain against anybody else can be much smaller. So:

**FPDEEP, Foul Play.** D8F (64 worlds, 8 turns, mean) as an online client (`deepplayer.py`), fixed 200k iterations, 504 pairs, 12 games at a time from 4 client processes (the earlier arms: 4 and 1; teams depend only on the order of the battles; a first start with 1 process was too slow and was stopped after 20 games, unscored), seed **8274960**: the teams on which this network has already played raw (61.01) and with the one-turn search
(66.57, FP-HONEST-PREREG.md). No time limit that could cut a search short. Paired with the one-turn arm:
- **DEEPER PAYS against a foreign bot** if the 95% lower bound of the paired difference is above 0; **NO GAIN** if the upper bound is below +1; otherwise inconclusive at this size.

The online bot changes to D8F if the confirmation says ADOPT and FPDEEP's upper bound is not below 0.
