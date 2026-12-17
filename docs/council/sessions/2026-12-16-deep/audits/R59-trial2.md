# R59: Codex on the switch, the scorer and the rule of TRIAL 2

2026-12-17, before any live game of FREE. Codex's findings, each with my check.

| Codex | my check and what was done |
|---|---|
| The old options behave as before; an arm is stable over reconnects | Right (I compared 100,000 battle numbers for the old split) |
| 1. Likeliest live-only loss: the wider search runs out of time, its single chunk of 64 worlds is thrown away and the raw network plays | **Right by the code** (`deepplayer.py`, `cut_short`). This is what the replay at 12 s measures; its limit of 2% now counts searches attempted, not decisions. The replay runs on a weaker card next to other work, so it is the harder case |
| 2. Reversing the order of the arms in the settings flips every battle | **Right.** The names are now sorted (`arms.py`); checked on 100,000 numbers. The old bot is drained before the switch |
| 3. A process that dies can lose the very battles it lost | **Right** by the code; this would favour the arm that crashes. Our log is no longer used: the scorer takes the arena's public list, and works the arm out from the number |
| 4. Settings, rated battles, the replay's denominator and the safety looks are open; a score is shown for too few battles | Right. Settings are a committed file, the others are written down, the scorer shows no score before all battles are finished |
| 5. Two arms can search at the same time, on one card; one arm's search cannot block the other's, two battles of the same arm can | Right by the code. Same for both arms; the arena has so far started the next battle after the last one, so overlaps are rare |
| 6. The pooled variance is an approximation, wrong for very unequal cells (90 against 10) | Right, but such cells do not arise from an even split. 1,500 simulated trials with a true difference of 5 points: the 95% interval held it in 94% |
| 7. Taking the first N by finishing time favours some outcomes | **Right.** Now by number, the order of the start, and all N must be finished |
