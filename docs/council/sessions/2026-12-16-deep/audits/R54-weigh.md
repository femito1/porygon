# Review of BELIEFS step 2 (weigh.py), 2026-12-16 22:35Z, before any score

1. **One pilot decision can be scored twice.** In Node, Magnet Pull Magnezone and Probopass both tried to switch on turn 2. Both switches were rejected, and the host returned a second joint request for turn 2. If only the retry was sampled by the pilot, both requests still pass `weigh.py`’s prior check with five initial switch probabilities of .009 and eight move probabilities of .119375 before the retry and .125 after. With a .10 gain on each emitted row, Python scoring printed **+5.33 instead of +2.67 points per 100 games** for a 25-game shard. [weigh.py:60](scripts/netv2_beliefs/weigh.py:60) · [weigh.py:108](scripts/netv2_beliefs/weigh.py:108)

2. **A later Trick can erase a legal earlier order from the replay.** In Node, Gengar missed Focus Blast on turn 1, then selected Shadow Ball on turn 2 as Espeon Tricked Choice Specs onto it. At turn 3, the particle held Specs. Replaying it at the turn-2 request installed Specs early and locked Gengar into Focus Blast. Shadow Ball got only the floor, .05/7. In a 64-particle Python example with corrected likelihoods from policy probabilities of .9 and .1 across equal halves, the bug erased **6.58 points per 100 games** in a 25-game shard where the winning action’s probability followed the affected hidden-move marginal. [weigh.py:73](scripts/netv2_beliefs/weigh.py:73) · [worlds.js:101](scripts/netv2_ledger/worlds.js:101) · [deep.py:94](scripts/netv2_ledger/deep.py:94)

3. **`real` can certify the bench Pokémon’s moves in the active slot.** I switched an already-seen Gengar out, then brought in Zoroark disguised as Gengar. In Node, `real` set active Focus Blast to **1** even though Zoroark lacked it. If that input error changes winning-action mass from .25 to .75 at one root, the `real` estimate shifts **13.33 points per 100 games** in a 25-game shard. [host.js:158](scripts/netv2_ledger/host.js:158) · [worlds.js:161](scripts/netv2_ledger/worlds.js:161)

4. **The contrast bounds assign two values to the same move.** With `told` and `shuffled` both moving .995 probability onto the same unscored action, Python printed **−26.53 to +26.53** points per 100 games in a 25-game shard. The contrast is exactly zero for every shared value of that action. [weigh.py:136](scripts/netv2_beliefs/weigh.py:136)

5. **Printed precision can reverse the decision.** In 25 identical games, moving .001494 probability from a loss to a win yielded **+0.996** for the estimate and both bootstrap endpoints. Python printed **+1.00 [+1.00, +1.00]**. With shuffled at zero, the display meets the match rule while the exact upper bound closes the experiment. [weigh.py:131](scripts/netv2_beliefs/weigh.py:131) · [PREREG.md:24](scripts/netv2_beliefs/PREREG.md:24)

Read-only fixtures. The running job’s frequency and score impact remain unmeasured.

# Claude's check of these claims

1. Possible, but not seen: step 1 met 2,473 decisions for 2,473 known ones with the same rule. The scorer now refuses a file with a decision twice.
2. Real, and it belongs to the method as EVIDENCE and INFORMED use it. The size given comes from an invented case in which every game is affected. Counted by `tricks.py`; the result is also shown with those decisions set to zero.
3. Real, but only in the arm `real`: 3 of 2,473 decisions had a copy or a disguise.
4. Right: the bounds of `told - shuffled` were too wide. Fixed.
5. Right, trivial: three decimals now.
All changes to the scorer were made before any score was seen.
