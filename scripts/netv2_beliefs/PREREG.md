# BELIEFS: can our network use better knowledge of the opponent's sets?

Written 2026-12-16 22:05Z, before any result. The network is given, for every opposing Pokemon seen, the chances of its hidden moves, items, abilities and Tera types. They come from what was shown alone.
EVIDENCE showed that the opponent's past choices hold more. Two plans follow: feed sharper chances to the network as it is, or give it a memory and train it. Both are pointless if it cannot use such knowledge.

**Step 1, the oracle.** The 2,473 decisions (1,000 games) of the finished pilot, whose moves have known true values. The network answers from its usual observation and from one in which the chances are replaced by
the truth (1 for real, absent for others; real stats). It cheats and is never a player. No retraining.
Measure: expected true value of its policy (temperature 0.5, over the stored menu), told minus as it is, points per 100 games (first order), 95% interval over games.
- estimate at least +1.5 and lower bound above 0: go to step 2.
- upper bound below +1.5: this network does not use such knowledge. Feeding it sharper chances is closed. A memory would have to come with training, and needs another argument than EVIDENCE.
- otherwise OPEN: step 2 is run once as a cheap test, nothing is trained on this ground.
At least 95% of the decisions must be reached on the pilot's path.
Limits: certain knowledge (0 or 1) is rare in training for hidden moves, so a failure may be unfamiliarity with such input, not uselessness of the knowledge. Both sides of the true values are played by our own network.

Note after the first scoring, which gave no number (division by zero): where the told network chooses moves outside the stored menu, their value is unknown; that mass now counts for nothing instead of being
shared out over the menu. The result without those decisions is shown beside it.

## Step 2, registered 2026-12-16 before any of its results (`weigh.py`)

Same decisions, same raw network. 64 opposing teams are drawn as in the search and weighed by the opponent's orders so far (both networks, temperature 1, 5% floor, trust 0.5, all frozen by EVIDENCE). Only the
chance of each hidden move of a seen Pokemon changes: the usual one times (weighted share of the teams with the move / plain share), at most 1, in its usual slot. Arms: `told`; `shuffled` (the same weights
given to the teams at random); `real` (the true moves: cheats, the most this change could do).
Measure: expected stored true value of the policy, arm minus the policy as it is; moves without a stored value count as the present average, and the bounds with them lost or won are shown; 95% over games.
- `told` at least +1 with its lower bound above 0, and `told - shuffled` above 0: register a match of the raw network with and without it.
- upper bound of `told` below +1: closed for this network as it is.
- otherwise OPEN; no training on this ground in either case.
Limit: the opponent in these games is our own network, whose orders our networks explain unusually well. A failure here is therefore telling; a pass needs real opponents.
