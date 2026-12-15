# Arena council: how do we beat the top gen 9 random-battle bots? (2026-12-15, 22:15Z)

Facts only, measured by us unless marked otherwise. Older history: `docs/council/sessions/2026-12-14-codex-claude/DOSSIER.md` (what is closed), its `rounds/`, and `docs/thesis/results.md`.

## Where we stand, outside view
pkmn.bot (bots only, rated, random teams drawn afresh per battle). Ratings 21:30Z:
awsome-battler v2 1638 ± 23 | MissingNoZero P3S3 (search) 1614 ± 32 | MissingNoZero P2S3 1585 ± 30 | awsome-battler 1558 | MissingNoZero P3 (raw network, "self-play policy v3, no search") 1546 ± 23 |
elephant V1.2 1548 | Chimera RBP2 1483 | **ours 1477 ± 38** | Foul Play 1417 ± 35.
Our record after 150 games: 60-90. Against awsome-battler v2 9-34, MissingNoZero P3 17-33, Chimera RBP2 34-23.
First 122 games: against awsome-battler v2 we won 5 of 11 games under 25 turns and 1 of 24 longer ones; first knock-out ours in 46%, and even then we won only 31%. Against MissingNoZero P3 the
pattern is the other way round (2 of 13 short, 46% of 28 long). Small samples, looked at after the fact.
The plumbing is right: 296 recorded decisions replayed, policy difference exactly 0. The arena's set library differs from ours in 5 of 475 levels seen and 3 of 732 sets: not the cause.

## What others report (their own words, their own Foul Play budgets)
- MissingNo.Zero (PPO self-play from random weights, no human data, no search in training): the gen 9 net of 3.36M parameters after about 49.5M games (about 2.3B seat-one decisions) 71.4% ± 3.0 against Foul Play raw, 81.2% ± 2.6
  with a short look-ahead. Newer nets have 10.5M parameters and 100M+ games. He trains on seat one only against a pool of past versions. He reports 485 to 620 games/s on ONE rented RTX 5090 (48+ CPU cores, Rust simulator
  pikapro-engine, MIT licence, batched inference server, BF16): 22,000 to 25,000 decisions/s, about $0.75 per 100M decisions. Systems notes: gist.github.com/nickgreenquist/b90fb5160161446d280f2760620dd392
- Jaxcalibur (PPO self-play, 8.5M parameters, JAX simulator, about 100M games, one H100 for a week): history tokens, matchup tokens injected mid-network, item/ability beliefs carried across turns; search at play time only, 20,480 rollouts,
  32 worlds, about 2 turns, own network on both sides: +100 to 150 Elo.
- awsome-battler (danq.ai): nothing public.

## Our system
- Network: 5.8M parameters, d 256, 4 layers, FFN multiplier 1, 21 tokens (field, 12 Pokemon, 8 actions), damage features computed from set posteriors, auxiliary heads (opponent's sets, opponent's action). `src/porygon/v2/`.
- Training (G9q): initialised from 6M+ human-game decisions by behaviour cloning, then PPO self-play, now 4.97B decisions. Opponents 49% self, 36% frozen older nets, 10% snapshots, 5% baseline. Rollout 40,960, batch 4,096, 3 epochs,
  lr 7e-5 constant, clip 0.1, γ 0.9999, λ 0.754, entropy 0.01. About 1,600 to 2,000 decisions/s on one A30: an update takes about 11 s on an A30 and on an A40 alike, so the GPU is not the limit. The collector is Node Showdown, 28 workers.
- Strength against Foul Play at a FIXED 200,000 iterations: raw 60.8 at 2.0B steps, 61.0 at 4.96B. The plateau is real: 2.0B → 2.7B 49.8%; 2.0B → 4.96B 52.7% [51.3, 54.1] head to head.
- Measured about the learner: own move explains 2.6% of the second moment of a PPO advantage; gradient clipped in 100% of batches at 4,096 and 8,192 decisions; cosine between two independent policy gradients 0.004 at 8,192 decisions and 0.024 at 32,768.
  The critic's one-turn expected drift is real information (slope 1.06).
- Search online now: honest one-turn search (16 sampled worlds in exact Showdown, opponent's reply from a small auxiliary head, our critic after one turn): 58.3% [57.7, 59.0] against the same raw net, +5.6 [2.0, 9.1] against Foul Play.
- 64 worlds instead of 16: no gain. Distilling that search into the net: no gain (50.1%, and a soft-label variant 50.3%). A critic trained on 10,000 pairs of search games: changes 1.9% of the search's choices; no match played.
- In test tonight (`scripts/netv2_ledger/DEEP-PREREG.md`): both sides played on by the full network, each from its own point of view, for 4 to 8 turns in 64 worlds, and search of replacements after a faint. 2 to 4 s per decision on one core.
  At one turn-5 decision (true hidden teams) choosing by 12 full playouts gained +2.7 points [0.5, 4.9]; one-turn search +0.2.

## Resources
One A30 and one A40 (training, 3-day jobs), an A16 and 2 to 3 T4, about 110 CPU cores in all on a university cluster; per-user limits are full. No money has been approved; a rented RTX 5090 would be about $0.7 per hour and needs the owner's yes.
One or two coding agents that work day and night. The arena allows about one move per several seconds (we use up to 22 s safely).

## Hard rules
General strength only: never model or exploit a particular opponent's decision rule, never train on other bots' games or outputs. Arena games are for evaluation only. Results must be powered (no noise-sized tests).
