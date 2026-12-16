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

**Step 2**: the same with the chances from EVIDENCE's weighted teams (nothing the player could not know). Registered separately.
