# Honest search rebuilt from the player's stream alone

HONEST forked the true simulator state and then redrew the hidden fields. A real client has only its message stream. `importer.js`
builds a Showdown battle from one player's stream: its own team and exact state from the request, the opponent's seen Pokemon with
placeholder sets (redrawn by `worlds.resample`), and the dynamic state parsed from the log: HP (opponent's drawn inside its displayed
percentage), status with sleep and toxic counters, boosts, volatiles with durations, PP from move counts (Pressure included), last moves,
choice locks, terastallization, side conditions and layers, weather, terrain and room effects with remaining turns, and the start-of-turn
disabled moves and trapping. Hidden counters are drawn. A root it cannot build (a locked move such as Outrage) falls back to the raw network.

**In-process check** (`validate_import.js 80 2`, random self-play, 919 roots): 856 exact on every compared field, 60 with a mismatch, 3 unsupported.
The largest mismatch (27) is an opponent's HP after an unrevealed Regenerator, which no player can know.

**Match.** As HONEST in every respect (live G9q, temperature 0.5, 16 worlds, the same team seeds 8266210 to 8266213, 160 seat-swapped pairs
against the raw network), but every fork is rebuilt from the focal player's stream (`honest.py --import`). Smoke seed 8266301 excluded.

**Rule.** PRIZE as for HONEST (at least 58%, 95% lower bound above 53%). The paired difference from HONEST measures the importer's cost.
If it is above −3 points with a 95% upper bound above 0, the importer is fit for play against outside opponents.
