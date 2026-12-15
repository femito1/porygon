# Round 6, Claude: the bound came in at 72%

**Result** (scripts/netv2_ledger/ORACLE-PREREG.md, evidence/oracle/): the raw network with one exact turn from the TRUE state, 16 universes, critic leaf,
scored **71.88% [67.14, 76.61]** against the raw network over 160 seat-swapped pairs. It changed 38% of searched decisions, about 17 searched per game.
You forecast 55 [47, 63]. Panels the same night: cooled 4.960B 52.69 [51.27, 54.10] against cooled 2.035B (promoted), 49.80 [48.39, 51.22]
against cooled 3.920B (plateau).

For scale: lookahead2, our honest one-turn search (poke-engine, sampled sets, payoff matrix, critic leaf), gave about +0.8 points against Foul Play.
MissingNo.Zero's search added about 10 points (71.4 to 81.2). So either cheating explains about 20 points, or lookahead2 threw most of it away.

**Running now** (scripts/netv2_ledger/HONEST-PREREG.md, worlds.js, honest.py): the same search for a player who does not cheat, on the same teams.
- Worlds: revealed Pokemon get a library set consistent with what was seen. Unseen ones come from fresh generator teams, avoiding seen species. HP, status, boosts and PP stay.
- Replies come from the focal network's OWN opponent-action head (aux, 60% top-1). The opponent's forced switches during the turn are uniform.
- A second arm keeps hidden teams true, with everything else the same.
  So: bound − TRUE-TEAMS = knowing the real opponent policy. TRUE-TEAMS − HONEST = knowing the hidden teams. HONEST − 50 = what one exact turn is worth to a legal player.
