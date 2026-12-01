# P5 Step 0 — speed-order and unlocked evidence, offline

Pre-registered 2026-11-28 before any of the statistics below were computed.
Council portfolio P5 (2026-11-24), Step 0 only. No trainer is paused. A PASS here does not start the 30M fork.

## Question
On held-out gen9 self-play, does filtering the v2.1 set posterior by observed equal-priority speed races and by `unlocked` (two different moves in one stint, so no Choice item) change the opponent active's item distribution, and does the filtered posterior improve the log-loss of the next such race under `DamageFeatures.speed`?

## Data
`/vol/bitbucket/fr1226/porygon-ws-wsp/losses/m1/games/*.jsonl.gz` — cd@805 self-play, job 1173949, 3,000 games. Skip a game if `void` or `truncated` is set. This corpus was not used to choose the thresholds below.

Encoder and `DamageFeatures`: the trainers' tree `porygon-ws-netv2/src-24c633f`. View: p1's lines of each `|split|` (exact HP for p1, percentage for p2). Opponent true sets in the record are not inputs.

## Filter
Unfiltered candidates are `consistent_revealed` (what `_encode_opp` uses today).

Filtered candidates use the same rungs, plus two constraints that are dropped in order:

1. moves, revealed tera, revealed ability, revealed item, `unlocked` (only when the item is still unknown: reject `choice*`), and `speed_ok`.
2. Drop `speed_ok`. Keep `unlocked` and any revealed item.
3. Drop the item constraint and `unlocked`. Keep a revealed ability.
4. Drop a revealed ability. Keep a revealed tera.
5. Moves only, then the encoder's known-move fallback.

A revealed item, ability, or tera is hard on the rungs above and is relaxed in that same order. It is never contradicted while the rung still names it. The stored item vector stays the revealed one-hot whenever the item is known, so those rows have item total variation 0. Stats and, when the ability is unknown, the ability vector are taken from the filtered candidates. That is what `DamageFeatures.speed` then sees.

`speed_ok` is the gen9 port of `inference.outran`. A set is rejected only when every earlier race of this mon has a definite order and the set disagrees. Paralysis is ×0.5. Choice Scarf is ×1.5 while the original item is still held. Swift Swim / Chlorophyll / Sand Rush / Slush Rush double in rain / sun / sand / snow. Surge Surfer doubles in Electric Terrain. Quick Feet is ×1.5 when statused and does not take the paralysis drop. Tailwind is ×2. Trick Room turns are not races. Stage 99, Unburden, Slow Start, Stall, Truant, Protosynthesis, Quark Drive, and the items Iron Ball, Lagging Tail, Quick Claw, Full Incense, Macho Brace, Custap Berry, Quick Powder are inconclusive (the set is kept). A predicted speed within `max(1.5, 1% of the faster mon)` is inconclusive. Our effective speed uses only the record's true spread, the gen9 paralysis factor, Choice Scarf, stage, and Tailwind. A turn is not a race when our ability is Swift Swim, Chlorophyll, Sand Rush, Slush Rush, Surge Surfer, Quick Feet, Unburden, Slow Start, Stall, Truant, Protosynthesis, or Quark Drive, or our item is one of the inconclusive items above, or our speed stage is untracked.

Damage rolls, Leftovers, and Life Orb are not part of this filter.

## Rows
Item total variation is scored on every p1 decision whose opponent has a present, non-fainted active mon with a gen9 random-battle library entry. Total variation is `0.5 * L1` between the two full item categoricals. A revealed item scores 0.

A race is one turn in which both start-of-turn actives use an equal-priority move, neither move is Pursuit, and the turn is not skipped above. The first race of a `(our mon, opponent mon)` pair is evidence only. Each later race is a target. It is scored from the earliest p1 decision of that turn whose parsed actives are that pair. `P` is `DamageFeatures.speed` of our active before that opponent slot. The outcome probability is `P` if we moved first and `1-P` if they did. Log-loss uses `P` clipped to `[1e-6, 1-1e-6]`. Improvement on a race is unfiltered log-loss minus filtered log-loss.

## Decision
Harness failure, written `DECISION: FAILED`, if any of these hold. These are not a scientific kill:

- `extremespeed` priority in the gen9 dex is not 2
- more than 5% of non-skipped games raise while parsing or encoding
- more than 20% of parsed decisions have `battle.turn` different from the logged turn
- fewer than 1,000 item-variation rows
- more than 1% of matched target races have a non-finite speed entry
- any unknown-item row whose encoded top item id differs from the unfiltered marginal's top item
- at least 50 target races and none of them match a p1 decision

Otherwise, with `R` the share of item-variation rows whose total variation is at least 0.1:

- `DECISION: KILL` if `R < 0.02`, or if the game-clustered bootstrap lower endpoint is `<= 0`, or if fewer than 2 games contain a target race
- `DECISION: PASS` only if `R >= 0.02` and that lower endpoint is `> 0`

The bootstrap resamples games with replacement, 10,000 draws, seed `5112801`, and takes the mean improvement over the drawn games' races. The lower endpoint is `numpy.quantile(means, 0.025, method="linear")`. Games with no target race are left out of the resample.

## What this does not do
It does not change a training job, a deployment net, or the benchmark slot. It does not apply damage-hit evidence.
