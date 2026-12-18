# AGAIN: would we move differently now if our simulated self could search again next turn?

Registered 2026-12-18 before playing or scoring the full sample. The combined input hash is `09c1f1b1d2f27bc92e67f99ad2d89307c4cf2a9f34672385a0e9babbb5052396`.
The launcher checks it before starting and before scoring. It covers the selected streams, both model files, the measurement code and settings,
the Rust binary, the compiled Showdown distribution and its Node packages, Node and Python executables, and the Torch version file.

**The assumption.** In our playouts the first move is searched, then the raw network plays our side to the end. The real bot searches at every request. A move whose worth depends on a precise follow-up
(setup, a pivot, a sacrifice) can look worse than it is. Proposed at least three times (audits R50, the councils of 12-14 and 12-15), never measured.

**Data.** Draw 1,250 recorded arena games using seed 9121900 after excluding the BLIND games (`blind-games.json`). `games.json` fixes the names and draw order.
Take the first ordinary decision with at least two legal actions in a game-specific random ordering and rebuild it from our own message stream.
Each game supplies one row. A game without a measured decision counts toward the failed-game limit. The data are for measurement only.
Trials used seeds 9121898 and 9121899. The four-worker timing run finished all 12 positions in 8 minutes 47 seconds, implying about 15 hours for 1,250 games on the A16.

**Measure**, per position, in hundredths of a win:
1. FREE's search (64 worlds, 8 turns, every legal move) runs twice, producing Q1 and Q2. The three best moves of Q1 are the finalists, or all the moves if there are only two.
2. In 16 sampled worlds each finalist is played in Showdown up to our next ordinary request. There we continue in three ways: a draw from the network at temperature 0.5 (what our playouts do), the network's
   favourite, and the pick of a small search (16 worlds, 4 turns, every legal move) that knows only the messages we would have seen.
   Each finalist gets two continuations for each distinct follow-up action. Within each continuation the three arms share the initial opponent order and battle seed.
   Later policy draws match by turn, seat and request count. Differences in requests or random events can desynchronise the draws.
   A failed inner search uses the same raw draw as the baseline, as live search does on fallback. The fallback count is reported.
3. c(a) = value with the searched follow-up minus value with the draw. Done for two independent sets of 16 worlds: c0, c1.
4. Fit the shrink factor s on the other four folds of games. It is the covariance of c0 and c1 divided by their average variance between finalists, clipped to [0, 1] and used at full precision.
   The old pick maximises Q1. The new pick maximises Q1 + s × c0. Ties favour higher Q1, then the original order of moves.
   The gain is (Q2 + c1) for the new pick minus (Q2 + c1) for the old pick. Repeat with c0 and c1 exchanged and average the two gains.

**Verdict**, from 4,000 bootstrap draws over games with s refitted in each.
For the lower and upper verdict bounds, fill missing judging worlds for each pair of observed picks with the least and most favourable possible values in each draw.
Use the 2.5th percentile of the lower gains and the 97.5th percentile of the upper gains.
This sensitivity check covers the scoring of the measured picks. Missing worlds can also alter which moves become finalists or get picked.

The line is **+0.27 hundredths a decision**, a conversion from one simulated match: FREE's gain over MIX was +0.63 here (BLIND) and +4.75 points per 100 games there, so +2 points need about +0.27.
With the errors of those two numbers the line could as well be +0.14 or +0.72; it is a threshold for spending effort, not a forecast.
- lower bound above +0.27: GO. Next comes a timed version that fits into the 10 to 30 seconds of a move; if it keeps the gain here, it goes to a match. Not a place online.
- upper bound below +0.27: DROP. This correction, measured this way, is too small for our purpose. It does not show that the assumption is harmless.
- otherwise OPEN: no extension of the sample, no match.
- NO VERDICT if more than 5% of games lack a measured position or more than 2% of worlds are missing in any of Q1, Q2, c0 or c1 across the measured positions.
- A position fails if a root search runs out of time, either root search loses more than 8 of 64 worlds, or the correction loses more than 4 of 32 worlds.

**Also reported, without a verdict:** the same for the network's favourite instead of the searched move (if it does as well, the cure is a lower temperature, which costs nothing); the unshrunk gain; the true
variance of the correction between finalists (covariance of c0 and c1); how often the pick changes.

**Failures.** A crashed process can restart twice from its last complete row. The scorer requires all four workers, the registered settings and exactly one row per assigned game.

**What it cannot show.** The small search, the judge and the playouts share the critic and the simulated opponent, so a bias in common looks real. Judging by c assumes that the follow-up search is what the
real bot does (it has 64 worlds and 8 turns). The measurement searches our next turn only. The simulated opponent uses its raw policy throughout.
