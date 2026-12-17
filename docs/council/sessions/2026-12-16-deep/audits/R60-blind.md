# R60: Codex on BLIND

2026-12-17, before any run. Codex's findings, each with my check.

| Codex | my check and what was done |
|---|---|
| 1. Where only one move passes 1% MIX plays a sample of the network, not that move | **Right**; the network's mixture now counts there. Its second half (MIX's narrower menu could keep other worlds) is right by the code but left as it is: one world counts in both or in neither, which compares the moves on equal terms |
| 2. Refused choices can be sampled twice; failed positions vanish; the number of worlds is not kept | **Right.** One position per request, every attempt logged with its worlds; no verdict if more than 10% fail. That the importer gives a damaged Substitute its full HP is true (`importer.js`), the same for all moves of a position |
| 3. Draws depend on the worker; an empty resample counts as 0 | Right; draws are keyed by game and request, empty resamples dropped, small groups not shown |
| 4. "LUCK" is too strong for an upper bound below +1; power 80% only if the truth is +2.1 | Right on the word (now BELOW TARGET). Its noise figures are guesses; 1,000 games in place of 600 |
| 5. Play the frozen picks to the end, then also with other networks | **The first half is built in** and part of the rule. The second only if the verdict is REAL |
| 6. The fork: a forced move has no valid policy ratio; the network practises what comes after the move, not when to choose it | Right that the ratio matters: in our PPO the forced action's probability under the behaviour must be the mixture's, not the policy's. The design, with a control fork that starts from the same positions, waits for the verdict |
