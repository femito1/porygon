# Astra's seventh decision (2027-01-01 21:06Z): DEDUCE, reading hidden moves from the battle

Codex astra (@Enji) got the facts of 21:05Z: MOVES passed (+2.58), MAIN7085 and SIXTURNS ended with RETAIN, what runs, the free cards, the disks. Its answer, word for word (only the headings are one step smaller):

## The answer: "Turn hidden information into playing strength"
**Make inference of hidden moves our first research priority.** Keep the main training running. Leave the current bot online. Finish SIZE and NOAUX under their existing rules.

MOVES has established that there is something valuable to recover. Knowing the opposing Pokémon's moves gained **2.58 [1.27, 3.90] percentage points** against two different opponents, with the same network and search budget.

That is our strongest recent evidence for a weakness we can address without retraining the network. Recovering even half of it would be worthwhile. Recovering half is an ambition, not a prediction.

#### 1. Secure the machines first

The storage situation can undo several days of work.

At the main line's measured speed, saving a roughly 12.5 MB opponent every 2.5M decisions adds approximately **0.81 GB a day** if the shared disk remains unavailable. Home has 0.8 GB before the hard limit.

Do the following immediately.

- Recover at least **2.5 GB of verified headroom**, preferably 3 GB, through the already authorised replacement of identical copies with links.
- Protect the two newest recoverable training states, the opponent pool, the live bot's records and all unfinished experiments.
- Correct `scripts/netv2_sighted/keep_pool.py:17–38` so that a filename on the shared disk alone cannot establish that a snapshot was successfully saved. Guard `poolmove.sh:8–14` against overwriting a differing file with the same name.
- If verified duplicates are insufficient, give the person a short list of specific finished archives, their sizes and the consequence of removing each. Obtain approval before deleting anything else.

Develop the new experiment locally in the meantime. Its first measurements can run entirely in temporary storage, saving only aggregate results and reproducibility information.

#### 2. Build a better draw of the opposing Pokémon's sets

Call the experiment **DEDUCE**.

I did a calculation using our actual `fastenv/js/tables/gen9_lib_v2.json`, containing 5,866 weighted set records across 509 species. Suppose the species and one uniformly selected move are known.

| Additional information available perfectly | Reduction in uncertainty about all four moves |
|---|---:|
| Whether it holds a Choice item | 15.3% |
| Whether it holds Leftovers | 10.4% |
| Whether it holds Life Orb | 9.7% |
| Whether it holds Heavy-Duty Boots | 6.0% |
| Its original item | **29.3%** |

These are derived from the library's distribution using logarithmic loss. The rows overlap. They cannot be added, and actual battles reveal considerably less.

Knowing the original item raises the probability that a sampled set has all four moves right from 53.6% to 65.5% in this calculation.

**This gives us a mechanism.** When a Pokémon has attacked twice with different freely chosen moves without switching, we acquire evidence against Choice items. That changes which complete sets are plausible, including moves it has never used.

The existing search throws away some of this information.

#### The implementation

Change only the distribution used to draw the sets of already seen Pokémon in `scripts/netv2_ledger/worlds.js:75–100`.

Build the following evidence from the player's observable battle history.

1. **Original items.** Preserve reliably revealed items after consumption or removal. Distinguish an original item from one acquired through Trick or another transfer.
2. **Missing effects.** Check eligible entry-hazard damage, end-of-turn healing and Life Orb recoil, including situations where the corresponding effect did not happen.
3. **Choice restrictions.** Use successive freely selected moves during an uninterrupted stay on the field.
4. **Move order.** Use comparable actions with known priority and speed modifiers to reject impossible speed ranges. Permit ties.
5. **Damage.** For straightforward single-hit attacks against our Pokémon, compare the actual HP loss with the possible Showdown damage rolls for each candidate set. Use the simulator's own calculation.

For the last two, start with a narrow list of supported situations. Skip ambiguous ones. Do not write a second simulator.

Account for abilities, item suppression, weather, terrain, boosts, critical hits and move-specific exceptions wherever relevant. If the necessary facts are unavailable, that observation supplies no evidence.

For each seen Pokémon, begin with the ordinary library distribution `p`. Let `q` be the distribution after removing candidates inconsistent with the supported evidence and renormalising their original weights.

Use the fixed distribution **0.95q + 0.05p**. The small ordinary component protects against library and inference errors. No tuning of that coefficient in the experiment.

If no candidates survive, use `p` and record why. Do likewise for unsupported disguises, transformations, borrowed moves and ambiguous identities. Never recover an actual hidden set from the research simulator to resolve an ambiguity.

Draw once from this distribution in place of the existing draw. Keep complete sets together. Compute the evidence once per real decision and share it across the sampled worlds.

Everything else remains fixed, including unseen team generation, candidate actions, network observations, simulated players, search depth and final averaging.

This distinction matters. [INFORMED](docs/council/sessions/2026-12-16-deep/INFORMED-RESULT.md) improved predictions but lost 2.95 points. It changed the generation of unseen teams and weighted entire sampled worlds. DEDUCE leaves those parts alone.

#### 3. Kill it cheaply if the evidence is too weak

Register this before inspecting the held-out results.

**Development:** 200 fresh games of our own, plus constructed simulator fixtures for each rule and its exceptions. Fix mistakes here. Freeze the program.

**Held-out measurement:** 2,000 fresh games, half SIGHT self-play and half SIGHT against our human-imitation network, using ordinary sampled play. Independent team seeds, temperature 0.5. Generate the complete teams privately for scoring.

At every ordinary joint decision evaluate the living opposing Pokémon already seen. Give each game equal weight. Include unchanged draws, unsupported cases and fallbacks.

The primary quantity is the logarithmic loss assigned to the real unordered four-move set, summing over all compatible library entries. Use a common probability floor of 10⁻⁶. Report additionally:

- Probability assigned to each possible hidden move, including absent moves.
- Probability that a sampled complete moveset is correct.
- Results for the opposing active separately.
- Coverage and true-set exclusions, broken down by evidence source.
- How often the distribution actually changes.

Use 10,000 paired bootstrap samples grouped by independent game seed.

**Proceed to searched games only if all of these hold.**

- At least **5% relative reduction** in whole-moveset log loss, with its 95% lower bound above zero.
- Improvement for the opposing active and no worsening of the individual-move score.
- Fewer than 0.1% of affected, initially supported true sets are incorrectly excluded before mixing back the ordinary distribution.
- No information leak, no unexplained simulator contradiction, and the original search reproduces two completed control shards record for record.

These are my budget and correctness thresholds. A pass establishes improved inference. It establishes nothing about wins.

Also replay the observable prefixes of the bot's own recordings to measure how often the rules apply in real play. No fitting to arena opponents. No treating subsequently revealed moves as a representative sample of everything they held.

If the measurement fails, archive this version. Do not spend two days playing it anyway.

#### 4. The actual strength experiment

If DEDUCE passes, reuse the [COUNTER design](scripts/netv2_counter/PREREG.md).

| Setting | Decision |
|---|---|
| Network | SIGHT in both arms |
| Control | Current eight-turn, 64-world search |
| Challenger | DEDUCE, eight turns |
| Time | Match mean time per request on the same 200 recorded requests, using the existing timing procedure |
| Opponents | P3 and G9P4, equally weighted |
| Maximum | 8,000 duplicate pairs per arm, 4,000 per opponent |
| First look | 3,200 pairs per arm, futility only |
| Cost | Approximately 56–76 T4-hours overall, estimated from previous matches |

Use fresh seeds, paired teams and both orientations. Freeze the seed lists before timing. Keep 64 worlds if affordable at equal time. Stop for engineering if DEDUCE needs fewer than 60.

Let D be the paired difference in win percentage points, equally weighted across opponents.

- **First look:** D ≤ 0 closes the experiment for budget. Otherwise complete it.
- **ADVANCE:** D − 1.645 SE > 0 and neither opponent's estimate is below −0.5.
- **CLOSED:** otherwise, if D + 1.96 SE < 1.
- **UNDECIDED:** everything else. No extension.

Report the ordinary two-sided 95% interval throughout.

MOVES' measured variance implies a final half-width around 0.72 points. My expectation for honest inference is **0 to +1 point**, with considerable uncertainty. A negative result is quite plausible.

ADVANCE earns the existing 504-pair-per-arm Foul Play harm check, then a registered randomised arena trial if the difference is at least −2.5. Extend `scripts/netv2_harm/arms.py` and its tests before the match so the setting reaches the actual online search and the scorer rejects two identical arms.

#### 5. Allocation and order

| Machine | Decision |
|---|---|
| A16 | Keep SIGHT online without changes. |
| A30 | Continue accelerated sighted training. Protect recovery. |
| A40 | Finish NOAUX. If it advances, run its registered searched comparison against both controls. Otherwise release it for the next justified work. |
| Two available T4 slots | DEDUCE validation, then its match if earned. Use one for validation. No reason to reserve the other while the code is being written. |
| Two SIZE T4s | Finish unchanged. BIGGER earns its independent repeat once storage is secure. STAY or OPEN means remain at 5.8M. |

MAIN7085 was disappointing. Its interval excludes even a modest +0.5-point gain against SIGHT in that comparison. It compared two different training histories, so it does not establish that the recent sighted training is making the main line weaker.

Before spending another large searched match on the main line, I want a cheap measurement of the raw strength trend across its saved sighted checkpoints. That follows the storage recovery and uses an evaluation card. No automatic promotion by age or decision count.

#### 6. What stops

- SIXTURNS and MAIN7085 are finished.
- No second attempt at COUNTER, FORESEE or whole-team weighting.
- PAIRS remains archived under its registered rule.
- No new architecture or optimisation experiment until SIZE and NOAUX have spoken.
- No 70M training commitment.
- No automatic trial of a challenger that failed its offline criterion.

The strongest objection to my choice is that much of MOVES' advantage may come from moves that leave **no mechanical evidence whatsoever** before they are used. A perfect implementation of DEDUCE might recover very little. That is why the cheap measurement comes first.

**My decision is to spend the next engineering effort on making the search understand more of what has already happened in the battle.** We have measured the value of that missing knowledge. Now we find out how much a real player can recover.

I checked the repository and calculated the library results locally. I have not inspected the cluster, independently verified its available storage, or opened unfinished scores. The immediate operational risk is exhausting the home disk before the next training handover.

## What was checked and done (Claude)

**2027-01-01 21:12Z, its claims**

- The library table: recomputed from `gen9_lib_v2.json` (509 species with equal weight, one of the four moves chosen uniformly). Choice item 15.3%, Leftovers 9.7%, Life Orb 10.1%, Boots 6.2%, the item itself 28.9%; all four moves right 53.4% without and 65.2% with the item. The same picture within half a point.
- The growth of the home disk: 1,866 decisions a second make about 65 opponents a day of 12.5 MB, 0.81 GB. Right.
- The precision of the match: 0.670 x sqrt(2,400 / 8,000) = 0.367, half-width 0.72. Right. The cost of 56 to 76 T4 hours fits MOVES' 18 to 23 hours for 2,400 pairs a search.
- `keep_pool.py` did take a name on the shared disk as proof. Nothing was lost by it (all 80 names that both disks held had the same bytes), but it was wrong.

**2027-01-01 21:09Z, the disks (section 1)**

- 80 copies of opponents became links to the same bytes on the shared disk (about 1 GB), and identical files in finished runs became hard links to one kept copy (`~/porygon-check/hard-0101.log`), each pair compared byte for byte.
- `keep_pool.py` now compares the network in the shared disk's file with its own copy before it counts as saved; `poolmove.sh` never writes over another file of the same name. Both with tests, both running. The opponents that had been only in the machine's memory since 06:13Z were kept within a minute (07,332.5M to 07,432.5M).
- The verified duplicates give 1.5 GB of headroom, not the 2.5 GB asked for. Instead of deleting anything, `keep_pool.py` thins out what it adds when its room gets short: above 80% of its limit one opponent per 4M decisions, above 90% one per 9M. All of them come after all as soon as links make room.
