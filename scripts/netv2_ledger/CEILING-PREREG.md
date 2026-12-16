# CEILING: what is perfect knowledge of the seen Pokemon's sets worth in games?

Written 2026-12-16, before any game of the new arms (only smoke runs of 2 pairs, other seeds). BELIEF measured +3.63 [0.76, 6.48] points per game (first order, own network on both sides, 2,473 decisions)
for knowing the real sets of the Pokemon already seen. Damage and turn order can mostly tell items and abilities, hardly which moves have not been used. Before inference is built, this asks how much each is
worth in played games.

**Arms**, all the search MIX of PERSONA (64 worlds, 8 turns, half human simulated opponent) against the same opponent (P3 with its 4-turn search), same 1,000 seat-swapped pairs (seeds 8268600 + shard);
2,000 new pairs, 4,000 new games:
- MIX: the finished arm of PERSONA, not played again. Without `--know` the changed program does the same as before (checked by Codex, audits/R47-ceiling.md).
- ITEMS: our search is told the original item and the ability of every opposing Pokemon it has seen; the set is drawn among the library's sets that have both and fit the revealed moves and Tera type.
- SEEN: it is told their whole real sets (moves, item, ability, Tera type, stats).
A Pokemon whose name was only worn by a disguised Illusion user counts as not seen. Cases that could not be told are counted in each shard.
The new arms cheat and are never players. The opponent's search is told nothing. Our network itself is told nothing: the candidate moves are chosen as before.
What is measured is the **gain of an oracle for this search against this opponent**. It is not a strict ceiling: a better search or another opponent could gain more from the same knowledge.

**Measure**: paired differences ITEMS - MIX, SEEN - MIX and SEEN - ITEMS, 95% intervals over pairs. At least 98% of the pairs in all arms, no errors.

**Rule**, first line that applies:
1. ITEMS - MIX has its lower bound above 0 and is at least +2: build inference from damage and turn order.
2. The upper bounds of both ITEMS - MIX and SEEN - MIX are below +2: no inference of seen sets is built.
3. SEEN - MIX has its lower bound above 0 and is at least +2, and SEEN - ITEMS has its lower bound above 0: the value lies in what items do not tell (moves, Tera type, stats); only inference from the
   opponent's choices could reach it, which needs its own registration.
4. Otherwise OPEN: no inference is built now, other work goes first.
A pass is not a forecast: real inference gets a part of it.

**Status 2026-12-16 18:10Z: parked, not run.** Third review (audits/R49-free-evidence.md): NO GO, a disguise as an already seen Pokemon can still borrow its real set, and the ITEMS pool can relax revealed moves. FREE and EVIDENCE go first.
