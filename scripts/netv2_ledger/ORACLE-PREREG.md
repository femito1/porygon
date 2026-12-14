# How much is one exact turn worth to a player who may cheat?

The luck data showed that the critic's one-turn expected drift, computed from the true state, predicts the winner with
slope 1.06 [0.97, 1.14]. This match asks what acting on that knowledge is worth.

**Design.** Live G9q checkpoint on both sides, temperature 0.5. At each joint decision the focal side scores every move its
network gives at least 1% by the mean critic value after one exact turn over 16 universes forked from the TRUE state, with the
same replies and dice for every candidate. It plays the best value + 0.01 × log(prior). Its opponent plays the raw network. Team pairs
are played twice with seats swapped. Arm "own" reads the focal side's critic and is primary. Arm "both" averages both sides' critics.
160 pairs per arm, seeds 8266210 to 8266213 (own) and 8266220 to 8266223 (both). Seed 8266200 is a smoke run and is excluded.

**Rule on the primary arm.** PRIZE if the score is at least 58% with a 95% lower bound above 53%: build the honest version, with hidden teams
sampled from the generator. DEAD if the upper bound is below 55%: exact one-turn search cannot matter with this critic, even when cheating.
OPEN otherwise. The focal side sees hidden information, so no score here is a claim about a legal player.
