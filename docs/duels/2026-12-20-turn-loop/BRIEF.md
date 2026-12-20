# Duel: what is the exactly right way to put a looped transformer into our network, and what gain can we expect?

The person rejected a hand-wavy proposal (`docs/council/sessions/2026-12-16-deep/TURN-LOOP-PROPOSAL.md`; read it, trust nothing in it). Wanted: a complete mathematical argument that has survived hostile attack. "Loops do not help" or "the loop is unnecessary, do X" is a fully acceptable outcome if proved or shown likely.

## Rules of the duel
- Every statement is tagged: **[T]** theorem or lemma with stated assumptions and a proof; **[M]** measured, with the file; **[D]** derived from M and T, arithmetic shown; **[A]** assumption, with what would falsify it; **[C]** citation, with link, only if you opened it. A number without a tag counts as false.
- No asymptotic waving: put OUR numbers into every bound and say if it is vacuous.
- You may run small numerical checks on this laptop (`.venv/bin/python`, at most 4 threads, 1.5 GB RAM, 10 minutes in total). Do NOT touch the cluster, start jobs, edit existing files, commit, or spawn agents. Write only in this folder, only your own files. No wandering through the repository: the files below are enough. At most 5 web pages.
- Maths in Unicode or plain ASCII in fenced blocks, never LaTeX. At most 2,500 words a round. Plain words around the maths.

## The network (src/porygon/v2/model.py, read `forward`)
Deployed: d = 256, L = 4 blocks, 8 heads, ffn_mult 1, 5.81 M trainable parameters. One set of tokens: 1 field, 6 ours, 6 theirs, 4 moves, 4 moves with Tera. Per-type FFNs, pair-feature attention bias per layer and head. Pointer policy head on action tokens, value head, auxiliary heads (hidden set, opponent's next action). No loop, no head about a future board. Trained by self-play PPO for about 5 billion decisions.

## Search (live)
64 sampled hidden teams x 8 simulated turns, our network plays us, half of the opponents are our own network S and half the human-trained P4, critic at the leaf, prior floor 1%.

## Measured facts (do not re-derive, do attack their use)
1. Depth: 8 layers judge "who wins" no better than 4: -0.17 [-0.43, +0.09] thousandths of a nat; scale 4.49. `DEPTH-RESULT.md`. (Judging, not choosing; 20 M positions.) A 2x-wide imitation network: 50.13 [49.09, 51.17] against the normal one.
2. Search against Foul Play: raw 61.01, one exact turn 66.57, paired **+5.56 [1.98, 9.13]**. 8-turn mixed search: one panel 66.57 (+0.00 [-3.74, 3.74] over one turn), later repaired bot 71.03 +- 2.65 on other seeds. Against our own network: one turn 58.3 +- 0.6 at best estimate; 8 turns +6.95 over one turn.
3. Playout depth, points a game, first order, against one turn: 2 turns +4.1, 4 +9.4, 6 +11.4, 8 +10.8, 16 +11.3, best by the truth +38.1. `TERMINAL-PILOT.md`.
4. Copying the search's choice (DISTILL2, 210,637 positions, 32 worlds x 4 turns): 43.5% of the possible gain on training positions, **3.2%** held out; 6x data 1.3 -> 3.2%. Match 49.60 [48.35, 50.85]. DISTILL (40 k): null. Labels are reliable: r = 0.885.
5. Rare-move lessons (true paired result of a dismissed move minus the network's move): share of the TRUE variance explained by the network 3.33 / 4.27 / 5.37% at N = 40,397 / 80,794 / 161,588 positions (K = 8 pairs). Noise of one pair over what the network does not explain: rho = 17.6. Cost of a position = 16.7 pairs. Only head and last block were trained. `scripts/netv2_rare/RARE-LABELS.md`, `KTUNE-PREREG.md`.
6. The search's favourite rare moves: +0.95 against S, -2.93 against P4, -2.42 against G9s.
7. The share of the true difference that is knowable from the player's own information: about 0.55 [0.51, 0.60]; the network's current share of the agreed part 0.143 [0.117, 0.168]; the critic after two sampled turns correlates 0.518.
8. **New, `scripts/netv2_reader/ceiling.py` and `.log`: the value of PERFECT foresight of turn t.** c_t(a,b) = E[critic after t turns | position, a] - the same for b, over hidden teams, luck and replies; the noise of the stored worlds is removed by independent halves. Rare moves only, mean true difference m = -4.37 points, s_t = explained sd against G9s when only S and P4 are simulated:

| t | 1 | 2 | 3 | 4 | 6 | 8 | 12 |
|---|---|---|---|---|---|---|---|
| s_t (points) | 5.75 | 6.42 | 6.71 | 7.00 | 7.10 | 7.14 | 7.29 |
| gain if played when the prediction is > 0 (points a decision) | 0.74 | 0.95 | 1.04 | 1.13 | 1.17 | 1.18 | 1.23 |

   The gain is E[max(0, m + s Z)] = m Phi(m/s) + s phi(m/s): very convex in s because m < 0. Check what that implies for an imperfect predictor with quality r (s -> r s), and what the same formula says for close decisions (m near 0), which are most of what search changes.
9. Cheap consequence labels: one simulated turn per candidate move plus one critic call per resulting board. Both sides' information sets are available.
10. Related: Looped Actor arXiv 2609.37432; Look Ahead, Speak Once 2612.15943 (needs step targets AND a bottleneck; deterministic, one player); Tank Trouble 2611.37965 (look-ahead as a lesson only did not recover the gain of look-ahead as input).

## Questions, all must be answered
Q1. **Object.** Define game, information state o, hidden state, opponent mixture, the target function. Any network, looped or not, is a function of o, so it cannot add information. State exactly which deficit (approximation, estimation, optimisation, wrong target) a loop could repair, and which of facts 1-8 shows we have that deficit.
Q2. **Is the loop necessary?** The strongest rival is the SAME trunk with multi-horizon future heads and no loop, and a second one is simply more direct labels (extrapolate fact 5 and price it). Prove or refute, under explicit assumptions, that weight sharing plus one target per loop needs fewer labels. Where does the argument break for luck, hidden teams, simultaneous moves?
Q3. **Error and number of loops.** Bound or derive the error after K loops from the error of one, for distributions, not points. Combine with fact 8 to get the best K.
Q4. **Exact architecture.** Equations with shapes: what is carried, how the candidate move enters, what is marginalised, where the opponent type enters, the output heads, the bottleneck, zero initialisation so that the new network starts equal to the parent, parameters, cost of a forward pass relative to now (it also runs inside 64 x 8 playouts).
Q5. **Exact losses and data.** Targets, proper scoring rules, weights, variance of the label and how pairing changes it, number of positions, whole network or not, how to prevent the known failure (memorising).
Q6. **Expected gain.** A forecast distribution, with a derivation: (a) share of the true difference explained, (b) points a game raw against parent, (c) raw against Foul Play, (d) inside the live search against Foul Play. Give median, 80% interval, and P(gain > 0), P(gain >= 2 points) for each. Use the performance difference lemma for per-decision to per-game and say where first order fails.
Q7. **Kill test.** The smallest experiment that would falsify the central claim, with sample size and power from the noise above, and the threshold fixed.

## Referee's correction after round 1 (fact 8)

Codex showed that the normal formula overstates fact 8's gains. I recomputed it without its code (`referee-check.py`) and it is right: the true differences have far heavier tails than a normal curve (kurtosis 17 at turn 1, 7 at turn 12), so most of them are near the mean. The spreads stand, the gain column does not.

| turn | spread s | gain, normal formula (withdrawn) | upper bound (Jensen) | gain with the measured shape |
|---|---|---|---|---|
| 1 | 5.75 | 0.74 | 0.39 ± 0.05 | 0.34 |
| 2 | 6.42 | 0.95 | 0.65 ± 0.08 | 0.51 |
| 3 | 6.71 | 1.04 | 0.85 ± 0.09 | 0.62 |
| 4 | 7.00 | 1.13 | 1.05 ± 0.11 | 0.71 |
| 8 | 7.14 | 1.18 | 1.56 (empty) | 0.85 |
| 12 | 7.29 | 1.23 | 2.05 (empty) | 0.95 |

"Measured shape" puts the noisy mean's standardised distribution on the true spread. It is an approximation: noise makes the shape look more normal than it is, more so at late turns. The bound holds for the best straight-line use of the foreseen number.
Consequence: later turns are worth relatively MORE than fact 8 said (turn 1 alone keeps about 36% of turn 12's gain on rare moves, not 60%), and every statement that used the normal formula on rare moves must be redone.

## Round 2 roles

Both first texts say "no loop". A verdict both sides share untested is worth little, so from here **the builder must make the strongest possible case FOR a loop** (exact equations), and **Codex defends "no loop" and attacks everything**.
