# One exact turn of search for a player who does not cheat

The true-state bound scored 71.88% [67.14, 76.61] against the raw network: PRIZE, so this is the honest version.

**Player.** At each joint decision the focal side draws 16 worlds from its own information: revealed Pokemon get a set from the
random-battle set library consistent with what was seen (moves, ability, item, tera); unseen Pokemon come from fresh generator
teams, avoiding seen species. HP, status, boosts, PP of seen moves and the field stay as they are. In each world the opponent's
reply is drawn from the focal network's own opponent-action head; the opponent's forced switches during the turn are uniform.
Every plausible own move (prior at least 1%) is scored by the focal critic at the next joint decision, with the same world,
reply and dice for every move, and the focal side plays the best value + 0.01 × log(prior). Forced switches are raw.
Opponent: the raw network. Live G9q net (sha256 8e110c66…), temperature 0.5.

**Arms**, 160 seat-swapped pairs each, the same team seeds as the bound (8266210 to 8266213), so all three are paired by team:
1. HONEST (primary): worlds drawn as above.
2. TRUE-TEAMS (decomposition, not a legal player): hidden teams true, everything else as in HONEST.

**Rule on HONEST.** PRIZE if at least 58% with a 95% lower bound above 53%: one-turn search is worth building into the bot
and into training. DEAD if the upper bound is below 55%. OPEN otherwise. TRUE-TEAMS minus HONEST prices the hidden teams; the bound
minus TRUE-TEAMS prices knowing the opponent's actual policy (and its network forced switches).

Smoke seed 8266300 (2 pairs, 4 worlds: 0 errors, 864 forks) is excluded.
