# Porygon
A Pokémon Showdown agent for random battles (gen9, gen4). In gen9 it is a transformer policy-value network
(about 5.8M parameters) trained by behaviour cloning on human games and then by PPO self-play (the main run, G9q, is past
5.4 billion decisions), playing with a playout search: in 64 sampled worlds both sides are played by networks for
8 turns, and the move with the best outcome is chosen. In gen4 it is determinized MCTS on poke-engine with a fitted
leaf evaluation. It is the subject of an MSc thesis (`docs/thesis/`, the full record of runs and results).

**Goal:** the strongest random-battle bot. The bar is Jaxcalibur (gen9, closed source: self-play transformer + pUCT,
peak 2557 Elo on the Showdown ladder) and the top bots of the [pkmn.bot](https://pkmn.bot) arena. Foul Play (pmariglia,
open source) is the strongest bot we can run ourselves, so it is the offline benchmark.

## Where it stands (2026-12-23; 95% intervals from duplicate pairs)
| | result |
|---|---|
| gen9, **live bot** (8-turn playout search, simulated opponent half our network and half a human-trained one, G9q cooled at 4.96B) vs Foul Play at a fixed 200k iterations | **71.0% ± 2.7** (504 pairs, fresh teams) |
| gen9, the same search before three repairs to how it rebuilds the battle (2026-12-16); one-turn search scored the same | 66.6% [63.7, 69.4] (504 pairs) |
| gen9, the same network raw (no search, temperature 0.5) vs Foul Play (200k) | about 61% (504 pairs, 2026-12-16; search − raw +5.6 [1.8, 9.4]) |
| gen9, **pkmn.bot arena**, live bot since 2026-12-19 | 540 of 1,501 battles won (36.0%): 33.3% vs awsome-battler v2, 34.5% vs MissingNoZero P4S4, 46.1% vs MissingNoZero P5 |
| gen4, search + fitted leaf eval vs Foul Play (200k) | 59.5% [56.7, 62.3] (1000 games) |
| gen4, raw network R1b-F-cd@640M vs Foul Play (200k) | 59.9% [56.9, 62.8] (1000 games) |

Foul Play's strength depends on its budget, so every Foul Play figure here fixes it at 200k iterations per search.
Beating Foul Play offline does not carry over to the arena: the best bots there are still clearly ahead of us.

**What the December experiments showed** (most pre-registered; rows in `docs/thesis/results.md`):
- **Our own network is a misleading opponent.** Searching 8 turns instead of one gains +6.95 [4.57, 9.33] points
  against our own network but about nothing against Foul Play (−1.15 [−4.92, 2.63]). Arena bots play orders our
  network gives under 2% probability in 15% of cases, against 2% in our own games. The live search therefore simulates
  a mix of our network and a human-trained one (+2.65 [0.51, 4.79] against a human-trained opponent).
- **Lessons on moves the network dismisses help the raw network only, so far.** Training a 64M-decision fork on playout lessons about moves it
  gives under 1% raised it to 75.5 against a human-trained network, against 73.5 ± 0.5 for seven networks trained
  without them. A second run with another seed scored 75.47: the gain (about +2 points, raw networks) is repeated.
  With the live bot's search it is not shown: +0.11 [−1.43, +1.66] against the blind network, +0.46 [−1.08, +2.01]
  against the live one (97.5% intervals), so the live network stays. The same networks without search, against the
  same two opponents, show the gain again (+2.04 ± 0.42): most of it is missing once both sides search.
- **Seeing its own Tera types makes the raw network stronger.** After 300M more decisions the sighted copy scores
  52.07 [51.75, 52.39] against its blind twin, and 1.89 [1.44, 2.33] points more against a third network of ours
  (one training run each). **It also wins with the live bot's search:** +1.47 [+0.67, +2.26] over the live network of
  the time on 12,000 pairs, the second half of them new games that repeated the first (+1.45 after +1.48): +0.92 ± 1.11
  against a human-trained opponent, +2.02 ± 1.13 against our own kind of network. The first network change that does.
  It comes from our own player: giving the same sight to the opponent that the search simulates changes nothing
  (−0.02 [−0.62, +0.58], 12,000 pairs each). **On pkmn.bot it is undecided:** +0.02 [−3.53, +3.58] points over the
  live network in 3,000 randomised rated battles. By the rule fixed beforehand it plays on. Since 28 December the
  main training goes on with these inputs too (from 6,786M decisions).
- **Telling the network what Terastallizing changes in damage helps a little, less than asked for.** After equal training
  time the network with these extra inputs scores +0.79 [+0.35, +1.24] points against its twin without them (20,000
  pairs, raw, one training run each). The rule asked for +1 point: undecided, not pursued.
- **Training against strangers carries over, but only a little.** Networks trained against one kind of outside opponent
  gained +0.39 points against another kind (one-sided 95% bounds [+0.01, +0.77], 15 runs, rule fixed before any run):
  a yes, but less than the 1 point fixed as worth having. No gain shown against a near-equal opponent.
- **Closed, don't retry as is:** distilling the search into the network (expert iteration, hard and soft targets,
  playout targets: the student memorises and does not generalise); 8 layers instead of 4; deeper MCTS with the
  network inside; a small CPU value net in the engine; searching every legal move; weighing hidden sets by the
  opponent's past orders; a looped transformer (forecast gain about 0); a third simulated opponent; a simulated
  opponent that sees its own Tera types; always searching the other Tera version of the favourite move (−0.38
  [−1.46, +0.71] at the first look, stopped by its rule); the main training's network after 300M more decisions
  (−0.84 [−1.95, +0.27]); six turns in more worlds instead of eight (+0.18 [−0.53, +0.89]); recipe changes
  (lr schedules, GAE λ, entropy schedules, a wider network, higher-rated human data). Training without the six side
  tasks of guessing the opponent's hidden information costs 1.61 [1.17, 2.06] points, so they stay.
- **More of the same training:** 16 saved networks over the last 647M decisions of the main training show no gain in raw
  strength (−0.50 [−1.54, +0.54] over the whole stretch, `scripts/netv2_trend/RESULT.md`).

**Running now:**
- **SIZE:** our network at 19.5M parameters against itself at 5.8M after equal training time
  (`scripts/netv2_size/PREREG.md`). Half way, raw: 50.38 [50.06, 50.70] for the big one, enough to go on, not a verdict.
- **DEDUCE:** a search that is told the opponent's hidden moves wins 2.58 [1.27, 3.90] points more
  (`scripts/netv2_moves/RESULT.md`), but that is cheating. So the bot now learns to work sets out from the battle so far:
  healing or recoil that did not come, two different moves and therefore no Choice item, who moved first, how much a hit
  took off. In 2,000 new games the real moves became 11.1% [10.4, 11.8] less surprising and no real set was thrown out
  (`scripts/netv2_deduce/RESULT.md`). Whether that wins games is what the match now measures (`MATCH-PREREG.md` there).

## Roadmap
1. Put online only what wins with search. The bot is now fast enough for three battles at once (227 an hour instead of
   95 against a stand-in for the arena; five at once is too slow), so that trials on pkmn.bot can take less time.
2. DIVERSITY's trend: does its small gain grow with longer training? Only then is a mix of opponents worth computing.
3. Network size: the network is small next to the arena's leaders; the size test (above) decides whether to grow it.
4. Learn from real arena losses (general weaknesses only, no modelling of one opponent).
5. Thesis and paper (`docs/thesis/`, `docs/paper/`).

## Layout
| | |
|---|---|
| `src/porygon/encoder.py`, `model.py` | battle → observation (field + 12 mon tokens); `BattleTransformer`, `MaskedPolicy` |
| `src/porygon/v2/` | v2 network: observation spec, encoder, model, self-play PPO (`train`), BC pretraining (`pretrain`), head-to-head harness (`evaluate`) |
| `src/porygon/fastenv*.py`, `fastenv/` | in-process Showdown battles (Node workers, no server) for collection and net-vs-net head-to-heads |
| `src/porygon/netsearch.py`, `scripts/fastenv/netsearch_*` | the network + search hybrid (margin rule) and its benchmark jobs |
| `src/porygon/replay.py`, `bc.py`, `scripts/fetch_replays.py`, `resim_inputlog.js`, `convert_replays.py` | human replay corpus: crawl, re-simulate input logs (exact first-person views), convert, BC |
| `src/porygon/env.py`, `async_env.py`, `pool.py`, `train.py` | self-play PPO: envs, async rollouts, opponent pool, training |
| `src/porygon/search.py`, `engine_worker.py` | `SearchPlayer`: poke-engine MCTS over sampled opponent sets (gen4, gen9) |
| `src/porygon/inference.py` | opponent set posterior: generator set library + evidence from the battle log |
| `src/porygon/selfplay.py`, `scripts/gen_teams.js`, `scripts/fit_eval.py` | engine-only self-play; fit the leaf evaluation |
| `src/porygon/data/eval_r1.json`, `eval_gen9_r1.json` | fitted leaf evaluations (gen4: the default; gen9: not yet the default) |
| `src/porygon/lookahead.py`, `expert.py`, `tune.py` | value lookahead; expert iteration; SPSA on the evaluation |
| `src/porygon/decisions.py`, `scripts/analyze_benchmark.py` | benchmark decision logs; pair-scored win rate, inference accuracy |
| `src/porygon/evaluate.py`, `tournament.py`, `play.py` | vs baseline bots; round-robin Elo; play on the official server |
| `src/gloria/` | alias of `porygon` (old name) so old checkpoints load |
| `scripts/build_engine.sh`, `patches/poke-engine-*` | poke-engine 0.0.48: gen4 durations, search options, tunable evaluation |
| `scripts/build_eval_server.sh`, `patches/showdown-*` | benchmark Showdown: duplicate battles, true teams logged |
| `scripts/build_set_library.js`, `score_inference.py` | set libraries (`data/<format>_library.json.gz`); offline inference scoring |
| `scripts/vs_foulplay.py`, `slurm_foulplay.sbatch` | benchmark vs Foul Play |
| `scripts/slurm_*.sbatch` | cluster jobs: train (and `--arm` experiments), search / net head-to-heads, self-play, fit, expert |
| `scripts/oracle_labels.py`, `probe_embeddings.py` | network diagnostics (oracle-labelled decisions; embedding probes) |
| `scripts/netv2_*/` | one folder per gen9 experiment: its pre-registration (`PREREG.md`), scripts and result |
| `scripts/pkmnbot/` | the pkmn.bot arena client, the live bot's settings (`best.json`) and its scoring |
| `docs/thesis/` | the thesis record: methods, every result with provenance, runs, compute, timeline |
| `docs/paper/` | paper draft, figure, literature review and search tool |

## Setup
```bash
git submodule update --init            # smogon/pokemon-showdown
cd pokemon-showdown && npm install && cd ..
python -m venv .venv && .venv/bin/python -m pip install -e .
scripts/build_engine.sh                # poke-engine 0.0.48 gen4 + patches (needs Rust)
WHEEL_DIR=/tmp/w GEN=9 scripts/build_engine.sh && .venv/bin/python -m pip install --no-deps --target .engine-gen9 /tmp/w/*.whl
node scripts/build_set_library.js 2000000 4 gen9randombattle   # only when pokemon-showdown/ changes (also gen4)
```
The generation is process-wide: `PORYGON_GEN=9 PYTHONPATH=$PWD/.engine-gen9:$PWD/src` selects gen9 (inference,
conversion, action space, set library, engine build). gen9 search runs without a network: MODEL `none`; the gen9
bot is the network with its playout search (`scripts/pkmnbot/`).

## Train
```bash
scripts/start_servers.sh 10 8100        # stop: scripts/stop_servers.sh
python -m porygon.train --async-envs --overlap-update --n-battles 60 --pool-battles 30 \
  --ports 8100-8109 --resume runs/<run>/final_model.zip --total-steps 500_000_000
```
Always `--async-envs --overlap-update` (lockstep decays to ~800 steps/s). `--pool-battles` adds battles against
past snapshots and baseline bots; `--anchor CKPT` evaluates against a fixed checkpoint and picks `best_model` by
it. The learning rate is `10^-4.23 / (8x + 1)^1.5` with `x` = steps / `--total-steps`.

v2 networks train with `porygon.v2.train` (cluster: `scripts/slurm_train_v2.sbatch RUN [args]`): lr 7·10⁻⁵ constant,
fp32, the in-process collector with `--no-overlap`, `--stacked-opp` (pool opponents batched; +13% steps/s after
its padding fix). Keep the snapshot cache (`--snapshot-cache`, plus `--snapshot-cache-cpu`) at least the pool size:
cache misses cut R1b-F's speed by about half. Deployment and evaluation nets are short lr-cooldown branches
(G9p-cd@104.7M beat G9p@105.0M 52.05% [50.42, 53.65]); the main run keeps its lr.

Cluster (Imperial DoC Slurm): settings in `slurm.env` (`SHA`, `RESUME`, `POOL`, `TOTAL`, `CHAIN`, `ANCHOR`; never
`sbatch --export`), then `sbatch scripts/slurm_train.sbatch --async-envs --overlap-update`. The job resumes from
its newest checkpoint, mirrors its run to the shared disk, pushes results, and requeues itself if its log is
silent for 45 min. Side-by-side experiment arms that cannot touch the main lineage:
`sbatch -c 16 scripts/slurm_train.sbatch --arm NAME START_ZIP TOTAL [train args]`. Raw-network head-to-heads:
`sbatch scripts/slurm_h2h_nets.sbatch N_BATTLES REF MODEL...`.

## Benchmark
```bash
sbatch --partition=long -c 24 scripts/slurm_foulplay.sbatch MODEL 100 4 [--fp-parallelism P] [vs_foulplay args]
sbatch --partition=long -c 24 scripts/slurm_foulplay.sbatch none 100 4 --gen 9 --eval-config FILE|stock
sbatch scripts/slurm_search.sbatch MODEL --opponent search [porygon.search args]
```
Games are duplicate pairs (same seeds, teams swapped) on a patched Showdown that logs the true teams. Output in
`runs/{foulplay,search}-<date>-<job>/` with `analysis.txt`. Pairing is worth only ~1.1–1.4× the games: a
400-game run is ±4.8 points and a 3-point difference needs ~2000 games per arm. Report 95% intervals from pair
means. Foul Play's default uses 2 core-seconds per move, our search 4; `--fp-parallelism 2` matches them.
Judge changes by general strength: confirm a Foul Play gain head-to-head against our previous search too.
Options: `--oracle revealed|all` (diagnosis), `--engine-python` (another engine build),
`--eval-config FILE|stock`, `--prior-weight` (default 0.25; 0 with MODEL none), `--log-oracle`.

The old gen9 hybrid (benchmark bot 11-11 → 11-17) is the player spec `netsearch:NET,margin=0.0212,temperature=0.5,ms=1000,samples=4,workers=11`
(`vs_foulplay.py SPEC --player spec`); the pre-registered runs used `scripts/fastenv/netsearch_slot.sbatch PLAN`
with the plans in `scripts/fastenv/plans/` (`stage3b.env`: hybrid and pure search vs Foul Play).

## Credits
- PPO recipe: Jett Wang, *Winning at Pokémon Random Battles Using Reinforcement Learning* (MIT MEng thesis, 2024).
- [poke-engine](https://github.com/pmariglia/poke-engine) (MIT) by pmariglia: the simulator behind the search.
- [Foul Play](https://github.com/pmariglia/foul-play) (GPL-3.0) by pmariglia: reference and benchmark; no Foul Play
  code is included here.
- [poke-env](https://github.com/hsahovic/poke-env) and [Pokémon Showdown](https://github.com/smogon/pokemon-showdown).
