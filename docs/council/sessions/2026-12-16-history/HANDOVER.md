# Handover from the Sikemux chat to the terminal session, 2026-12-16 ~17:15Z

The session was open twice. The user asked for one copy, the terminal one, and for everything from the chat to move there. The chat copy launched no cluster job and edited none of CEILING's files. It leaves no timer, watcher or process. Everything already running (live trial, CEILING) is the terminal session's.

## What the user asked and was told
Question: is this the cleverest approach to search, should we strip all assumptions from it, and what about Jaxcalibur being "full network no search"? "We need more of those clever insights."

Answer given in the chat:
- Jaxcalibur does search (20,480 rollouts, 32 sampled worlds; its author credits search with ~100-150 Elo and the network with most of the strength). Source: jaxcalibur.github.io.
- The user's instinct holds anyway: pkmn.bot lists MissingNoZero P4 as "Self play policy v4 (no search)", and our old one-turn search scored 38% of 420 games against it. The network is the bigger gap.
- Search always needs some rule for the opponent. lookahead2 was near the assumption-free end: +1.3, not significant, against Foul Play.
- Two ideas to test: history on real opponents, and an opponent that may adapt within limits.
- Two failures: DISTILL2 (49.6), and the idea that our critic only understands self-play.

## Evidence that may be in no other file
- Critic calibration on 399 arena games, 11,104 positions: log loss 0.499, slope 1.05 [0.92, 1.26]; AUC 0.656 (turns 1-8), 0.773 (9-16), 0.904 (17+). The human-trained critic scored 0.520. Script: cluster `/vol/bitbucket/fr1226/pikapro/replies/cal.py`. It tests positions, not differences between moves.
- MissingNo.Zero gen9 against Foul Play, at its own budget: 71.4% without search, 81.2% with it, after ~49.5M self-play games and no human data. Ours: 61.0 raw, 66.6 with search, at 200k iterations. The budgets differ, so the size of the raw gap is not known.
- Old search by arena opponent: awsome-battler v2 26% (227 games), MissingNoZero P4 38% (420), MissingNoZero P3 39% (181), AWRorus 49%, Chimera 58% (596), Ex Nihilo 61%.

## The history claim, after two Codex reviews (CODEX-1.md, CODEX-2.md; prompt in PROMPT.md)
Claim: K5 and K6 rejected battle history only against opponents without memory (cd1350, P4, the heuristic bot; held out: BC-P3, max power), so they say little about real opponents.
- Both reviewers agree that no live human or arena bot played, so real opponents remain untested.
- Both correct the claim: a memoryless opponent still leaks its hidden set through its choices, so the gates were narrow rather than meaningless.
- K5 scored the opponent's private action-slot index (the same move can carry different labels), mean-pooled 8 events, and kept the timestamps in its "shuffled" control.
- K6 ran without protocol events, and its recurrence left out species and candidate priors. It kills that recurrence only.
- What the network cannot see: the last move used (Encore, Choice lock), who moved first in earlier turns (Scarf), damage and missing recoil (Band or Life Orb), switch patterns. The search sampler recovers some of it; the network does not.

## Proposed next steps (nothing started, nothing registered)
1. **History test.** Small matched heads on human replays rated 1500+: full current observation, plus ordered history, plus shuffled history with the timestamps removed. Score the public identity of the move or switch, and hidden sets only where later revealed. Hold out players and battles; arena streams are for evaluation only. Suggested kill: 95% upper bounds exclude the minimum relative gain (one reviewer says 1%, the other 1.5%) on both targets. First confirm the parser recovers known locks and speed races.
2. **Limited-reply root search (as in piKL).** The opponent starts from the predicted policy and pays tau x KL to leave it. Compare the fixed prior, one intermediate tau and sampled minimax on identical worlds, leaves and budgets, then paired games. Tie replies across worlds the opponent cannot tell apart. Lookahead2 played a gated argmax of its mixture, so sampled play there is untested.
3. **Why the raw network is weaker.** Both reviewers rank credit assignment first (own action explains 2.6% of the advantage's second moment). Other candidates: opponent pool, update clipping, auxiliary gradients, matchup features. Rankings are judgement; no probe was run.

CEILING bears on step 1: it prices hidden-set knowledge in games.
