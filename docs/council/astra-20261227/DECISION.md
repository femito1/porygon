# My decision for Porygon

**I would change the direction of the campaign.** Keep the main training going, finish SIZE, accelerate arena testing, and put our next research effort into improving how our own network understands battles.

I would stop spending substantial compute on variations of the simulated opponent.

We're 120 rating points behind first place. On a conventional Elo scale, that's approximately the difference between winning 33.4% and 50% against the leader. That's an illustration of the scale of the problem. We need several substantial improvements, or a breakthrough.

## 1. What happens tonight

**Finish TRIAL 3 exactly as registered.** The higher estimate plays. If the interval includes zero, the scientific verdict remains undecided. I would accept that uncertainty and move on.

Then qualify concurrent battles. This is the biggest immediately available reduction in waiting.

| Concurrent battles | Estimated time for 3,000 battles |
|---|---:|
| 1 | 55 hours |
| 3 | 18 hours |
| 5 | 11 hours |

These assume proportional scaling from 55 battles/hour. Actual matchmaking and hardware throughput remain unknown.

I found two issues with the planned timing test.

- The first 60 mock battles assign **39 to LIVE and 21 to SIGHT**, measured using the actual assignment function. SIGHT would need 47.6 answers per game to reach the registered minimum. Recent real games averaged 35.6.
- The mock generates new teams and random opposing moves on every run. Comparing concurrency levels therefore includes unnecessary differences in workload.

Use balanced, reproducible mock games, continuing until both arms meet the existing sample requirements. Keep the timing and reliability limits unchanged. Test three first, then five. Use five if it passes and delivers at least another 20% throughput.

Ask the owner to change the account setting only after qualification.

Sources: `mock_arena.py:149–156,231–247`, `mock_battle.js:14–18`, `lanes_gate.py:25–40`, `scripts/netv2_size/PREREG.md:49`.

## 2. Allocate the machines differently

| Machine | My decision |
|---|---|
| parrot | Dedicated arena service. Keep heavy disk work away from timing tests. |
| dipper | Continue G9q until its scheduled boundary, then make it sighted. |
| gpuvm33 | Finish the current G9P4 allocation. Save it and redirect its successor to challenger training. |
| dove01 | Finish the file comparison and SIZE rehearsal. Then the new search experiment below. |
| dove02 | Finish SIGHT's reference games. Then evaluation capacity. |
| dove03/04 | Finish SIZE under its existing rules. |

Gen 4 stays stopped.

### The main network becomes sighted

Start from the **latest uncooled G9q**, retaining the optimizer, counters and opponent pool. Enable its own Tera information using the proven SIGHT recipe. Keep a recoverable blind checkpoint.

I would do this even if LIVE narrowly wins TRIAL 3. A statistically convincing arena loss by SIGHT would change my mind.

Measured evidence for SIGHT:

- +2.07 points directly against its blind twin.
- +1.89 against an independently trained network.
- +1.13 with search against the blind twin.

The strongest objection is that the searched improvement appeared principally against our own family of networks. Its arena value remains unknown.

At 1,650 decisions/s, another 300M decisions costs approximately **50.5 hours**. Cool a separate copy then and evaluate it without interrupting the main line.

Historical transfer measurements suggest another billion decisions buys roughly 3–6 Elo against outsiders, raw. At present speed that is approximately one week. Continuing training is worthwhile, but I would never rely on that alone to catch first place.

Sources: `scripts/netv2_sight/RESULT.md:5–15`, `SEARCH-RESULT.md:8–32`, `docs/council/sessions/2026-12-16-deep/TRANSFER-RESULT.md:7–25`.

## 3. My first new experiment

**Let the search reconsider whether to Terastallize when it already likes a particular attack.**

I investigated this myself using the completed BLIND experiment. I kept unfinished results sealed.

Today, if the network likes Thunderbolt but gives Tera Thunderbolt less than 1% probability, the search generally cannot choose the latter. The reverse also happens.

I tested one precise change. Add the otherwise excluded counterpart of the network's favourite move, retaining the ordinary search scoring and charging the extra choice the penalty associated with a 1% prior. Preserve the original decision unless the additional choice beats it.

The archived experiment contains two independent sets of simulated worlds per position. I used one to choose and the other to judge.

| Exploratory measurement | Result |
|---|---:|
| Recorded games | 999 |
| Positions | 2,972 |
| Additional choices admitted | 1,399 |
| Decisions actually changed | 38 |
| Estimated improvement when changed | +7.50 [5.27, 10.28] |
| Estimated improvement across all positions | +0.096 [0.057, 0.145] |
| Additional move branches | 50.8% |

Intervals are 95% bootstraps grouped by game. Units are percentage points of simulated winning probability per decision.

**Twenty-six of those 38 improvements in choice occurred where the existing bot would skip search entirely.** That matters for the implementation.

This is promising enough to test. It is also easy to fool ourselves here. Both simulations share the same opponent assumptions and value network. The data were collected with the older blind player. The broad version of this idea, searching everything, gained 4.75 points against P3 and subsequently lost 3.77 against Foul Play.

My decision:

1. Implement this one rule, with an exact unchanged-control check.
2. Use the TRIAL 3 winner. Calibrate worlds to equal mean thinking time using recorded requests.
3. Play 3,000 fresh duplicate pairs per arm, equally divided between P3 and G, with search on both sides.
4. Advance only if the combined 95% lower bound exceeds zero and neither opponent shows a negative point estimate. Otherwise close it.
5. Require the usual independent Foul Play harm check before an arena trial.

Estimated cost is about **21 T4-hours**, extrapolating from SIZE's match budget. No threshold sweep.

My honest expectation is somewhere around zero to one arena percentage point, with considerable uncertainty.

Sources: `scripts/netv2_blind/measure.py:65–84`, `scripts/netv2_ledger/deepplayer.py:53–65,89–90`, `docs/council/sessions/2026-12-16-deep/FREE-RESULT.md:7–10,28–35`.

## 4. My main research bet

**Teach the network explicitly what damage Terastallizing prevents.**

I inspected the damage calculation and network inputs. We already calculate an additional attacker row for our Terastallized active Pokémon. We feed its outgoing damage into the corresponding action tokens.

There is no equivalent explicit defensive calculation.

The network can learn that a particular Tera type changes an incoming Earthquake from lethal to harmless. We could calculate that directly.

I want one experiment adding:

- Incoming damage and knockout risk before and after our own Tera.
- How much each attack loses against plausible opposing Tera types, using the existing observable type distribution.

The second quantity is conditional on the opponent using Tera. We must keep the decision of whether they use it separate.

This uses information available to a legitimate player. It needs very few additional weights. It could improve the policy, the value estimate and decisions deep inside the search.

The exploratory arena analysis found 5.6 of 5.9 excess points of value optimism after turn eight. Opposing Tera turns were particularly costly. That identifies a place to investigate, although it establishes no cause.

**Budget:** one matched 64M-decision training comparison from the same sighted checkpoint. Verify damage calculations against the simulator first. Initialize the new feature connections at zero so the starting policy is preserved. Compare at equal training time.

Require at least +1 raw point with a positive lower confidence bound on fresh games before paying for searched evaluation. A raw win alone earns no deployment.

I estimate a plausible successful gain of 1–2 searched points. Failure is entirely possible. This is the experiment I would give gpuvm33's successor.

Sources: `src/porygon/v2/damage.py:591–614`, `src/porygon/v2/model.py:385–414`, `fastenv/js/encoder_v2.js:408–411`, `scripts/netv2_arena/WHERE-RESULT.md:3–17`.

## 5. SIZE stays. The 70M commitment goes.

Keep every existing SIZE decision rule, including the repeat requirement. We have already paid much of the cost, and the result will determine how we spend future training compute.

- **STAY or OPEN:** continue at 5.8M.
- **BIGGER:** repeat as registered and evaluate the winning checkpoint against the actual incumbent.
- **Repeated BIGGER:** adopt 19.5M as the preferred architecture if its serving cost and arena performance justify it. Measure the feasibility of further growth separately.

I would authorize no 70M training campaign today. Even two successful width comparisons would establish evidence for 19.5M, with considerable uncertainty about the next jump.

Finish the SIGHT reference games. Whether SIZE beats its small control and whether either checkpoint beats our incumbent are separate questions.

## 6. What I would stop

| Direction | Decision |
|---|---|
| More simulated-opponent variants | Close. TWIN measured −0.02 [−0.62, +0.58]. |
| DIVERSITY expansion | Defer. +0.39 and no demonstrated near-peer gain. |
| RARE expansion | Close. Repeated raw improvement largely disappeared with search. |
| Additional depth, broader MCTS, ordinary distillation | Keep closed. |
| Continuous second blind training line | Repurpose at its next boundary. |
| Gen 4 | Remain paused. |

Sources: `README.md:25–51`, `docs/thesis/results.md:697–700`.

## 7. Fix two operational risks immediately

I checked the cluster read-only. The shared filesystem had **13 GB available out of 176 TB** at inspection. That is an immediate threat to the entire schedule.

All long-running jobs need local-first writes, verified copies, retry after a full disk and recovery independent of the laptop. SIZE has already demonstrated the need. Its final workers should also use unique temporary output paths before publication. TWIN previously suffered corrupted compressed files from competing writers.

The December 29 handover has another problem. The dedicated successor depends on the current job ending at 09:02 UTC. It cannot be ready for the planned 08:15 handover. There is a backup through gpuvm33, but it needs an explicit second handover back to the dedicated successor, safely before gpuvm33 expires. Keep timing experiments out of training allocations.

Sources: `scripts/netv2_size/PREREG.md:40–44`, `scripts/netv2_twin/PREREG.md:33–35`, `scripts/netv2_ledger/deep_worker.sh:15–17,29–34`.

## My priorities, in order

1. **Protect uptime and qualify concurrent arena play.** Potentially save 37–44 hours per 3,000-battle decision.
2. **Make the main line sighted.** First new checkpoint approximately 51 training hours after conversion.
3. **Test the missing Tera counterpart.** Approximately one T4-day.
4. **Finish SIZE and use its actual result.**
5. **Train the defensive Tera feature challenger.** This is my preferred next architectural improvement.

The most important change is how we judge progress. I want a succession of challengers that demonstrate strength with search and then face the incumbent in randomized arena battles. Our leaderboard position is the goal. Raw matches and internal benchmarks determine which challengers deserve that opportunity.

**Limits of this review:** I changed nothing, submitted no jobs and opened no unfinished scores. The new archived analysis is exploratory. Neither its transfer to the sighted network nor any arena gain is established.
