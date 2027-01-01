# DEDUCE: reading the opponent's sets from the battle. Registration of the cheap measurement

Written 2027-01-01, after the development games and before any held-out game; fixed by the commit that adds this file. The idea, the sizes and the thresholds are Codex astra's (`docs/council/astra-20261227/DECISION-9.md`, sections 2 and 3).

## Question

MOVES (`../netv2_moves/RESULT.md`): a search that is told the hidden moves of the opposing Pokemon wins 2.58 [1.27, 3.90] points more. How much of that can an honest player know? First and cheaply: does what the battle has shown make the drawn sets more like the real ones?

## What changes

Only the draw of the set of an opposing Pokemon that has been seen (`worlds.js`, `resample`). Today: a set of the library that fits the shown moves, ability, item and Tera type, by the library's weights (p). With DEDUCE: 0.95 q + 0.05 p, where q is the library without the sets that the battle rules out. One throw of the dice in both. Unseen Pokemon, candidate moves, the network's view, the simulated players, depth and averaging stay as they are. 0.95 is fixed and was not tried out.

`evidence.js` reads the player's own message stream and nothing else:

| source | what rules a set out | where it says nothing |
|---|---|---|
| item | the item it came with, also after it was knocked off, eaten or swapped; an Air Balloon that was not announced | items that came from somebody else |
| hazard | damage from Stealth Rock or Spikes: no Heavy-Duty Boots; none from Stealth Rock: Boots, or Magic Guard | |
| heal | hurt at the end of a turn and no healing: no Leftovers | Heal Block; full HP at any moment of that phase |
| orb | an attack that did damage and no recoil: no Life Orb | Magic Guard, Sheer Force; the attacker fainted; our item was used up |
| choice | two freely chosen moves in one stay: no Choice item | called moves, Struggle |
| order | both chose a move: Showdown's own priority and speed for each candidate set, ties allowed | a switch before the first move, Quick Claw and the like, Encore, full paralysis |
| damage | a plain single hit on our Pokemon: the loss must be one of Showdown's 16 rolls for the candidate set (after a knock-out: at least our HP) | moves and abilities on two fixed lists, several hits, anything between the move and its damage, a substitute, 1 HP left, Roost in that turn |

Nothing is used under Magic Room, Embargo or Neutralizing Gas, for a changed ability, a transformed Pokemon or one that was a disguise. If no set is left, or the shown moves fit no set, the draw is the usual one.

## Development (may be looked at, and was)

- Random play, about 3,700 games in several rounds, to find mistakes. Found and repaired: Heal Block that ends just before the end of the turn, the shape our own Zoroark wears, a status that a request does not show yet, Roost, a Tera type after Revival Blessing. In the last 1,000 games one real set was thrown out (the last of these, repaired afterwards) among about 30,000 (Pokemon, source) pairs.
- 300 games of an old network (G9q at 605M) on the laptop: loss -12.9% [10.9, 15.0], 0 of 3,793 real sets ruled out.
- 200 games of SIGHT (100 against itself, 100 against P3), seeds 8307000 to 8307003 and 8307500 to 8307503: loss -11.1% [9.0, 13.2], 0 of 1,846.

Nothing was tuned on these numbers; the repairs are mistakes about the rules of the game.

## The held-out measurement

- 2,000 new games with independent teams: 1,000 of SIGHT (`7969697382c42b9d`) against itself, 1,000 of SIGHT against the human-imitation network P3 (`620146b08a5302ff`). Ordinary sampled play, temperature 0.5, no search. Seeds 8308000 to 8308003 and 8308500 to 8308503, 250 games each, used nowhere before.
- Our side is SIGHT, seat = number of the game modulo 2. At every joint decision each living opposing Pokemon that has been seen is graded, also where nothing changed and where the draw falls back. Every game counts the same (the mean over its graded Pokemon).
- Main number: the log loss of the real four moves, in any order, summed over all library sets that have them; floor 10^-6. Besides: every single move that it could still hide, the chance of all four right, the active Pokemon alone, how often the draw changes, by source how often the real set was ruled out.
- 95% intervals from 10,000 paired samples of whole games.

## Rule

PASS, and only then a match with search is prepared:

1. the loss falls by at least 5%, and the lower end of its interval is above 0;
2. it falls for the active Pokemon alone too, and the single moves are not worse;
3. of the changed draws that could give the real moves before, fewer than 0.1% rule the real set out (before the 5% are mixed back);
4. no error; the evidence from a client's stream alone is the same as from the simulator's (`tests/test_deduce.py`), and the search without DEDUCE plays two finished shards of MOVES again record for record (`control.sh`).

Otherwise this version is archived and no searched game is played. One score; no extension. A pass says that the guesses are better. It says nothing about wins: INFORMED predicted better too and lost 2.95 points.

Also counted, for information only: how often the rules speak in the bot's own recorded arena games (`arena.js`). Nothing is fitted to them.

## The program

Checksums of the files as they are measured (sha256, first 16 places): see `FROZEN.txt`, written with this file.
