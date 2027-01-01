# MOVES: result (scored once, 2027-01-01 20:55Z)

**BUILD.** Told the real moves of the opposing Pokemon it has seen, our search wins **+2.58 [+1.27, +3.90]** points more (rule: at least +2, lower end above 0, both opponents above 0). Better guessing of the hidden moves is worth building. The told search cheats: this is the ceiling for the moves, not a gain we have.

| | mean of the two | against P3 (human-trained) | against G9P4 at 3.290B |
|---|---|---|---|
| usual search | 58.40 | 62.62 | 54.17 |
| told the hidden moves | 60.98 | 64.42 | 57.54 |
| **told − usual** | **+2.58 [+1.27, +3.90]** | +1.79 ± 1.84 | +3.38 ± 1.88 |

95%, two-sided; SE 0.670; 1,200 duplicate pairs a search and opponent, all 600 shards, network `7969697382c42b9d` on our side in both. Played 2026-12-31 on dove02 and gpuvm35, registration unchanged at the score. The interval against P3 alone reaches 0 (−0.05).

- **Told:** 11.8 million Pokemon, counted once a drawn world; 93% of them had a hidden move. Drawn as usual: 0.21% (disguises and borrowed moves 0.18%, Ogerpon's Tera forms without a library set 0.03%).
- **What it holds:** the moves, and what the moves say about item, ability and stats, because the told search draws only sets with exactly these moves. It does not hold the Pokemon that have not been seen.
- **What it does not say:** how much of it honest guessing can recover. An earlier attempt to weigh teams by the opponent's past orders lost 2.95 [−5.41, −0.49] by another route (`docs/council/sessions/2026-12-16-deep/INFORMED-RESULT.md`).

File: `~/porygon-runs/moves/RESULT.txt`.
