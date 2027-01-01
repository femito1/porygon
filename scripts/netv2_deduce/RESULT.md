# DEDUCE: result of the held-out measurement (scored once, 2027-01-01 21:38Z)

**PASS.** Reading the battle makes the drawn sets clearly better, and it never threw the real one out. The match with search is registered in `MATCH-PREREG.md`.

2,000 new games (1,000 of SIGHT against itself, 1,000 against the human-imitation network P3), every game complete, no error:

| | drawn as before | with DEDUCE | change |
|---|---:|---:|---|
| log loss of the real four moves | 0.726 | 0.646 | **-11.1% [10.4, 11.8]** |
| the same, the active Pokemon alone | | | -10.0% [9.4, 10.5] |
| the same, single hidden moves | | | -11.7% [10.9, 12.5] |
| chance of all four moves right | 60.2% | 64.1% | |
| chance of the right item | 84.6% | 91.1% | |

| condition of `PREREG.md` | found |
|---|---|
| 1. loss at least 5% lower, lower end above 0 | 11.1%, lower end 10.4% |
| 2. better for the active Pokemon too, single moves not worse | both better |
| 3. fewer than 0.1% of the changed draws rule the real set out | 0 of 20,607 |
| 4. no error; a client's stream gives the same evidence; the search without DEDUCE plays finished shards of MOVES again | no error; `tests/test_deduce.py`; two shards the same, record for record (634 of 634, 648 of 648) |

- The draw changes for 14.6% of the seen Pokemon at a decision, and takes 0.8 ms.
- 25 times a single source spoke against the real set (21 item, 3 heal, 1 damage, of more than 320,000 uses). None of these was a changed draw that could have given the real moves before, so condition 3 does not count them.
- In 399 of the bot's recorded arena games the draw would change for 15.7% of the seen Pokemon. Of 802 items that were shown later, one had been ruled out before: a "Scream Tail" that was hurt at the end of a turn without Leftovers. It was a Zoroark that was never unmasked: the real Scream Tail came in on the next turn with full health, and at the end of the game a "Palossand" had the first one's 76% health, its poison and its Tera type. Its moves fit no set, so the draw was the usual one.

The two shards that are the same were first played on an A40, like the control. Two more had been played on a T4: every game ended the same, and 9 of 691 and 12 of 482 records differ; the first difference of each is in the fourth decimal (rounding between the two kinds of card).

**Audit, asked for by Codex astra afterwards** (no new verdict): the same 2,000 games played again from the same seeds, every number above the same to the last digit; the filtered sets themselves, before the ordinary 5% come back, could still give the real four moves in every case in which the library could (0 lost).

What it does not say: whether the bot wins more. INFORMED predicted better too and lost 2.95 points.

Files: `~/porygon-runs/deduce/{HELDOUT.txt,ARENA.txt,heldout,control-a,FROZEN.sha256}`.
