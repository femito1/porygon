# Timeline

Compiled 2026-11-17 from `git log` (389 commits on `main`; commit times are UTC except 27 commits up to 2026-10-24 made
at +01:00, converted here), memory notes, `.orchestra/ORCHESTRATOR.md`, `PLAN.md`, the stream HANDOFFs and the cluster
result files. Each item: date (UTC) — what — why / evidence (commit or file). Result ids refer to `results.md`.
Provenance: dates from commits or file timestamps are [M]; "≈" marks [E].

## Phase 0 — first prototype (2025-03-02 → 2025-03-03)
- 2025-03-02 22:13 — first commit `25462f2` "first version of project"; 3 more commits to 03-03 (training loop starts,
  battles "spam started"). Then **no commits for 19.5 months** [M git].

## Phase 1 — rebuild as self-play PPO, GlorIA → Porygon (2026-10-19 → 10-25)
- 10-19 15:36 — `59f2d08` "Rebuild GlorIA as self-play PPO on poke-env 0.16". **User decision:** follow Jett Wang's MIT
  thesis recipe (methods, not his work) [M memory `wang-thesis-recipe.md`, modified 10-19]. First run dir
  `gloria/runs/20261019-140413`.
- 10-20 — checkpoint tournament, Foul Play runner, RunPod automation (`8832938`); opponent pool (`a1696ed`);
  **network-guided search player on poke-engine MCTS** (`9481474`); Slurm training job with auto-resume (`205d632`) —
  training moves from RunPod (fallback; balance ~$2 on 10-21) to Imperial DoC Slurm (gpucluster2) [M memory].
- 10-20 — first results: 60M net 83.5% vs SimpleHeuristics, 95% vs MaxBasePower (v1-01/02).
- 10-21 — `7020fa8` **rename GlorIA → Porygon**; Foul Play benchmark; search 49% vs Foul Play with the 91M net, raw net
  16.5% (v1-06/07). Ladder: both accounts (porygon-agent, femito) bot-flagged; datacenter IPs locked ⇒ official-ladder
  games only from the laptop [M memory `project-rename-porygon.md`].
- 10-22 — expert iteration (`3a927e1`); 10-23 asynchronous rollouts (`24547c0`, ~6 s → ~1 s per rollout GAE), overlapped
  update (`7e0bd56`).
- 10-24 — 400M checkpoint (`runs/20261024-135245-300664`); 10-25 500M (`runs/20261025-195826-301040`, later the
  benchmark default); 10-26 600M (`runs/20261026-082356-301120`) [M run dirs].
- 10-25 — search with the 400M net beats Foul Play 55.0% ± 4.9% (job 300964) (`28cb698`); expert iteration ties its
  source (v1-12); **v1 value lookahead** in the search does not help (s4-01…03, `9426935`, `1d4e2d6`).

## Phase 2 — search vs Foul Play, inference, fitted leaf evaluation (2026-10-26 → 11-03)
- 10-26 — search fidelity: gen4 taunt/encore/confusion durations, substitute HP (`f55ae4c`) ⇒ engine patch.
- 10-27 — **duplicate battles** on a patched Showdown, decision logs, analysis (`02c5e57`); all later benchmarks are pairs.
  Pooled default search 52.6% (fp4-01). Oracle runs (`052fbd0`): +8.8 / +12.9 with old inference (fp4-10/11).
- 10-28 — **incident:** node images moved `/usr/bin/python3` to 3.14 and some nodes had no 3.12 ⇒ venvs rebuilt on a
  standalone CPython 3.12.16 [M memory `imperial-slurm-training.md`]. Inference from Showdown's own generator (`42aaf31`).
- 10-29 → 11-01 — root PUCT (`cf76924`), damage evidence (`eeff34c`), Bayesian root game and regret matching
  (`00b7a05`, `d04f94f`): none beat the default; sampled root game −13 points (fpr-307072). Baseline 54.5% ± 1.5% (fp4-02,
  `038fb2e`, 11-01).
- 11-02 — **QOS change:** a16 jobs capped at 4 CPUs in QOS normal ⇒ 24–48-CPU jobs move to `--partition=long` [M memory].
- 11-03 — **fitted leaf evaluation** (`3a40ed7`, `c6b56b8`, `abf5305`): 59.2% vs Foul Play (fp4-04), made the gen4 default.
  The README first quoted ±1.1 (a standard error), later ±2.2 (pair-mean 95%).

## Phase 3 — diagnosing the network, gen9 port, paper (2026-11-03 → 11-08)
- 11-05 — oracle labels for logged decisions (`dbee3a6`; the "methodological trap", dg-04); embeddings found never to
  leave their init ⇒ `--embedding-lr-mult` arms (`2c0845c`; no gain, v1-14/15); **incident:** an arm deadlocked for 8.7 h ⇒
  45-min stall watchdog (`37db029`); raw-net h2h job (`19219c0`).
- 11-06 — `--fp-parallelism` for compute-matched benchmarks (`0226baa`; fp4-05/06); paper outline (`588f3be`).
- 11-07 — **gen9 port** (`532e833`, `4f5e17a`, `a848267`, `2dec70f`): `PORYGON_GEN`, gen9 engine build, tera actions,
  MODEL `none`. **Incident / bug:** Rest/Sleep-Talk sleep-turn count (poke-env adds 3 per Sleep Talk turn) pushed the engine
  past MAX_SLEEP_TURNS ⇒ MCTS panic (NonFinite); fixed in `006ff76`; data logged before 11-07 has the Rest-duration bug
  (also: self-play PP 16 made stall loops infinite, fixed in `532e833`). First paper draft (`be56c30`); every number re-derived
  (`5d51467`).
- 11-07/08 — gen9 pure search vs Foul Play 51.7 / 53.3 / 53.3 (g9s-01…03): the gen9 fit gives no measurable gain.
- 11-08 — literature review, 1,587 records screened (`906ec4d`); README rewritten around "network-first" (`f0e3cf3`).
  Laptop disk < 1 GB free [M memory].

## Phase 4 — the network-first campaign (2026-11-08 → now; orchestrator + 4 streams)
**Why:** the research report (`.orchestra/research/REPORT.md`, 11-08) found MissingNo.Zero's ~3M-param PPO net beats Foul
Play 61.6% (gen4) / 66.7% (gen9) with no search, while our raw v1 net scored 46.2% ⇒ "our net's weakness is a recipe
failure" [M memory `literature-review.md`]. **User decisions 11-08:** goal = the best bot in gen9 and gen4 random battles,
beat Jaxcalibur; never distil Jaxcalibur (challenge games for evaluation only); human crawl gen9 rated ≥ 1500 only; yes to
looking into the bot registry [M memory]. Work split into streams netv2 / data / fastenv / wsp, each with a worktree, branch
and cluster dir; a shared benchmark-slot ledger (`.orchestra/PLAN.md`).
- 11-08 (107 commits that day) — observation spec v2.0 → v2.1 (`b8a1b3e`, `1d2574e`); v2 model and PPO trainer (`5f60a4f`,
  `ceb0875`); fastenv in-process Showdown (`6b9646a`, `b5cfbbe`); polite replay crawler (`d319b8c`); exact first-person
  reconstruction from input logs (`67e223b`); BC (`e3b55fc`, `a530999`); search-label generation (`826eac3`). P1 frozen 22:43.
- 11-09 01:11 — v2 trainer guards (`be71647`); 03:43 **incident:** netv2 pool workers hung (forkserver preload left forked
  workers without poke-env's POKE_LOOP thread; every pool baseline player hung, R1's opponent mix silently missing) ⇒
  `972726f` + pool alarm. 04:14 sequential-testing design (wsp, `3f38ba4`); **user 11-09:** sequential tests for internal
  go/no-go only, headline numbers fixed-n [M memory]. 06:45 P2 frozen, 17:35 P3 frozen. 12:14 **partition change** (`long` =
  dove03–04 only; dove01–02 via `training`). 12:40 GPU swap (G9p → A30 job 718701, G9s → A16 job 741849). G9s (from
  scratch) loses to G9p (P1 init) at 10/25/50M (v2g9-09…12) ⇒ G9s parked. Netsearch prototype (`b3ba041`).
- 11-10 00:04 — `24c633f` (stacked-opp fix), the src snapshot every trainer still runs. 01:06 **user decision: G9q = option
  A** (G9p's recipe from P3) (`3517cc4`). 10:14 netsearch Stage 2/3 pre-registered (`4c879d7`). Actor-stream adopted (speed
  1.38×, non-inferior over 5M; v2g9-19/20), then **reverted** 15:25 after the 25M drift check (46.0 vs control 49.6, v2g9-21;
  `d735897`). Stage 1 re-score bug (records of both sides shared an id) found and fixed before registration (`9ac4785`).
  G9p-cd > G9p ⇒ cooldown branches become deployment nets (v2g9-13).
- 11-11 — Stage 3a/3b: the hybrid beats pure search 55.0% and Foul Play 56.2% ⇒ **gen9 benchmark bot** (ns-05/07). G9q beats
  G9p step-matched at 25M / 50M ⇒ **G9q becomes the main gen9 run** (g9q-01/02). U7 frozen 17:55. 18:10 data-host
  self-submission parse failure (submit-plugin banner on stderr), fixed `029c1c5`.
- 11-12 01:43 — **first merge of all streams into `main`** (`1049e1a`, `3e9fab5`, `0f5a5b7`, `d979250`); orchestrator may push
  `main` after merged tests pass (user OK 11-12) [M PLAN.md]. U7: quality matters at equal size (bc-10). V3 gates P1/P2 pass;
  **user decision ≈ 11:30:** V3 goes to a Rust port (design only until GO); 18:59 V3 I1 FAIL ⇒ V3 parked (ns-10…12).
  G9r (lr anneal) and G9t (λ 0.5) arms start; G9r undecided at 50M (g9q-05).
- 11-13/14 — re-freeze #1 trigger passes (g9q-13) but the slot test does not adopt (ns-09). G9t-cd loses to G9q-cd ⇒ STOP
  (g9q-10). R1b-F passes its 300M watch (v2g4-08/09). **User 11-14:** every approved multi-step pipeline must be a
  cluster-side job chain (the laptop sleeps and agents die with it) [M PLAN.md].
- 11-14/15 — first raw gen9 net above Foul Play: G9q-cd@605M 57.5% (400 g), **58.8% ± 2.9% confirmed** over 1000 games
  (g9q-14/17); vs our search 52.5% not confirmed (g9q-16). 11-15 merge of streams (`c4a82d8`, `1499065`).
- 11-15 — **user decisions:** full delegation of campaign choices to the orchestrator ("make all the choices yourself. I
  trust you to achieve the best result"); stream agents must be short-lived (a netv2 agent was flagged at ~700k tokens);
  G9q2 seed-variance run (`2b95226`). R1b-F's stale follow-up rule (would have reset 360M steps to 7.5M) found and disarmed
  [M memory]. Bet 1 lookahead2 written (`fbe7c87`) and pre-registered (`5efda5c`); entropy-schedule arm (`cb76f75`).
- 11-16 — **Bet 1 GO**: lookahead2 beats its raw net 53.17% (ns-14). bf16 SKIP (g9q-20); G9q2 shows seed variance < 2 points
  (g9q-19); G9qent no gain (g9q-22); NNUE gate 1 **FAIL** (ns-16/17); prior test #2 inconclusive (v2g4-12). P4 frozen
  17:56 (READY), BC-P4 ≈ BC-P3 (bc-15), G9-P4 starts on the A40 21:11. **conf800: Milestone 1 CONFIRMED** — raw cd@805
  beats our pure search 55.5% (g9q-23); vs Foul Play 57.8% (g9q-24). Gap assessment told to the user: ≈ 135–165 Elo to
  Jaxcalibur ⇒ route = a search that scales with thinking time, then expert iteration. **User ≈ 22:50:** goal adds a raw
  network as strong as Jaxcalibur's; "do 1 and 2" (loss-pattern analysis + Foul Play calibration). 23:45 loss patterns
  (dg-01). Merges 17:29–17:34 (tests 189 pass / 38 skip / 0 fail).
- 11-17 00:30 — scale-gate pre-registration signed off (`7d861a7`); 00:33 merges, `main` = fd6fd06 pushed (199 / 38 / 0).
  ≈ 02–05Z G9-P4 beats G9q step-matched at 25M and 50M ⇒ **CANDIDATE**; decision: keep both (G9q main on the A30, G9-P4
  challenger on the A40) (g9q-25/26). **03:36 incident: G9q stopped at its step cap** (netv2.env v19 `TOTAL=1e9`): three
  successors exited at the cap, the watchdog wrote `CHAIN_STOPPED` at 03:42 and the **A30 allocation was lost**; fix
  11:25 netv2.env v20 (md5 9fc5196d, cap 3·10⁹ for G9q only), successor 1174222 verified 12:02 at 1,002.1M steps; the
  check-in now flags STALE / STEPCAP [M ORCHESTRATOR.md, netv2 HANDOFF]. 10:23 scale gate chain B: T2 FUTILITY (ns-21).
  10:24 **LA2-FP NOT SHOWN**: lookahead2 58.20% vs Foul Play, +1.30 ± 4.01 over its raw net (ns-18…20).
- Pending at compilation: LA2-H, fpcal, scale gate T1, later G9-P4 readings.

## Incidents (index)
| date | incident | consequence / fix | source |
|---|---|---|---|
| ≈ 10-2x (undated) | an rsync of `src` into the cluster repo under a running training job crashed it (workers spawned later imported new modules next to old ones) | rule: never change code a running job imports; trainers run from read-only `src-<sha>` snapshots | memory `imperial-slurm-training.md` |
| 10-28 | cluster Python moved to 3.14 / missing 3.12 | standalone CPython 3.12.16 for every venv | memory |
| 11-02, 11-09 | QOS and partition changes | `--partition=long`, then `training` | memory |
| 11-05 | arm deadlocked 8.7 h | 45-min stall watchdog `37db029` | git |
| 11-07 | Rest / sleep-count bug ⇒ engine panic; data before 11-07 affected | `006ff76`; data flagged | git, PIPELINE.md |
| 11-09 | netv2 pool-worker hang (forkserver + POKE_LOOP) | `972726f`, pool alarm guard | git |
| 11-10 | Stage 1 re-score matched rows by id only | fixed `9ac4785` before registration | NETSEARCH-PREREG.md |
| 11-10 | actor-stream drift | reverted `d735897` | v2g9-21 |
| 11-11, 11-14 | data host self-submission parse (submit banner) | `029c1c5` | data HANDOFF |
| 11-12 | V3 I1: CUDA-graph capture error (unpinned host→device copy) | graph configs untested; I1 failed on eager configs | V3-I1-PREREG.md |
| 11-14 | Showdown h2h hang at websocket login (0 games) | hang guard (kill after 12 min, void, replay) | `$C/runs/h2h-20261114-152241-1136569` |
| 11-15 | ~700k-token stream agent | short-lived-agent rule | memory `agent-token-budget.md` |
| 11-15 | stale R1b-F follow-up rule could reset 360M → 7.5M | disarmed (`runs/r1/FU.started`) | memory |
| 11-17 | **G9q step cap**: stop at 1.0B, A30 allocation lost | netv2.env v20 (cap 3e9), STALE/STEPCAP alerts | ORCHESTRATOR.md |
| 11-19 | Foul Play websocket handshake timeouts at harness start (slow shared disk), 0 games: fpcal arm L 1174394 (dove04), F1350 1228320 (dove01) | voided, replayed with the same seed (PLAN rule); not node-specific | `$C/runs/conf1350-void1/NOTES.txt` |
| 11-18 → 11-20 | R1b-F hold chain (a job step) died with its job at a hand-over; a later trip waited 1.7 h for a decision | relaunched in the new job (hold-chain-r3.sh); job-step chains must be re-armed after every hand-over | `$C/runs/g4r1bf-hold-chain/NOTES-r3.txt` |

## Standing user decisions (index)
2026-10-19 Wang recipe · 10-2x maximum speed, accept FairShare cost, no heavy jobs on the laptop · 11-08 goal (best gen9/gen4
bot, beat Jaxcalibur), no Jaxcalibur distillation, crawl ≥ 1500 only, bot-registry yes · 11-09 sequential tests internal only
· 11-10 G9q = option A · 11-12 V3 → Rust design; orchestrator may push `main` · 11-14 cluster-side pipelines · 11-15 full
delegation, short-lived agents, G9q2 · 11-16 raw net as strong as Jaxcalibur's; "do 1 and 2" · monthly random-battle sets only
at new runs; benchmark server only with a re-baseline (undated, PLAN.md) · the user warned against an un-designed "testing
random stuff loop" (undated, memory `benchmark-method.md`). [M memory / PLAN.md / ORCHESTRATOR.md]
- 2026-11-18 16:41Z — A40 job 1173274 reached its 3-day limit; successor 1173283 (gpuvm33) resumed G9-P4 exactly (upd 5853 @ 243,290,742 → upd 5854 @ 243,332,444) [M `runs/g9/20261118-164715-1173283/G9P4/train.log`]; its slurm header names the generic g9 resume file, the g9p4 branch overrides it with the lineage's own checkpoint (netv2.env v20). Restart flag re-armed 16:58Z.
- 2026-11-18 17:40Z — T4 job 1137378 (R1b-F) reached its limit; successor 1173311 (dove01) resumed exactly (upd 11576 @ 482,186,281 → upd 11577 @ 482,227,948) [M `runs/g4r1bf/20261118-174152-1173311/R1bF/train.log`]; restart flag re-armed 18:27Z.
- 2026-11-18 17:28Z — G9-P4 vs G9q @245M 50.5 [49.1, 51.9]: the P4 head start washed out (results g9q-28); G9q stays main.
- 2026-11-18 21:12Z — BIGNET: a 2×-wide BC net (11.6M params) trained on the same P4 data as BC-P4 plays even with it (50.13 [49.09, 51.17], 8000 g; held-out policy CE −0.001); at matched compute it is worse (47.99). Capacity is not the bottleneck of BC at 12M decisions. The bigger-net arm stops at this size (pre-registered). [M `docs/thesis/data/bignet/RESULT.txt`]
- 2026-11-19 00:23Z — scale gate T1 FUTILITY: deepen D4 vs D1 51.72 [49.16, 54.40] (1200 g) ⇒ FLAT, the deeper-search route stops (results ns-25).
- 2026-11-19 06:38Z / 10:33Z — fpcal SENSITIVE: raw cd@805 vs Foul Play 61.3 / 57.8 / 54.9% at 50k / 210k (time-based) / 800k iterations, −3.2 pts per 4× budget (fpc-02…04); arm L was first void (Foul Play websocket handshake timeout, job 1174394) and rerun with the same seed. Decision: new headline Foul Play runs at a fixed 200k iterations/state.
- 2026-11-19 10:34Z — ExIt-LA2 stage 1 starts (fastenv helper job 1229025, dove02): cd@805 fine-tuned toward lookahead2's played policy vs toward its own policy.
- 2026-11-19 10:56–11:39Z — G9q-cd@1350 cooldown branch INLINE in G9q's job (final `runs/g9q-cd1350/final/01355036714.pt`, md5 6cf40c0c); G9q relaunched in place, counter continues (1,350,851,430 → 1,350,894,821) [M `runs/g9q-cd1350/STATUS`].
- 2026-11-19 11:52Z — **R1350 SUCCESS**: cd@1350 beats cd@805, MUE 52.05 [50.45, 53.62] (3400 g, look 17) ⇒ new deployment-net candidate; F1350 released (g9q-29).
- 2026-11-19 12:32Z — F1350 attempt 1 (job 1228320) void: Foul Play never connected (websocket handshake timeouts for 30 min, slow shared disk), 0 games; 12:50Z replayed unchanged with the same seed as job 1238699 [M `$C/runs/conf1350-void1/NOTES.txt`].
- 2026-11-19 14:32Z — **F1350 CONFIRMED**: raw G9q-cd@1350 vs Foul Play gen9 59.1 [56.2, 62.0] (906 g; two Foul Play instances stopped accepting after 4–5 games) (g9q-30) ⇒ cd@1350 = deployment net. LA2-1350 (lookahead2 adoption test, PREREG d2308e2e) starts: δ* 0.0075 for cd@1350, 500 pairs from 15:31Z.
- 2026-11-19 ~16:00Z — CSG asked the top /vol/bitbucket users to free space (filesystem 99% full; ours ≈ 314 GB by CSG's count, 351 GB apparent). User approved deleting 5,264 old opponent-pool snapshots (126.9 GB) and 689 eval-time model copies (16.6 GB) from netv2 mirrors no job reads (live mirrors, pool/frozen, checkpoints, finals, results kept); manifest `/vol/bitbucket/fr1226/porygon-thesis/deleted-20261119-pools-evalsnaps.tsv.gz`.
- 2026-11-19 22:23Z — **LA2-1350 ADOPTED (NON-INFERIOR)**: lookahead2 on cd@1350 (δ* 0.0075) vs lookahead2 on cd@805 51.20 [48.36, 54.04] (1000 g, 6.8 h) ⇒ gen9 benchmark bot = lookahead2 on G9q-cd@1350 (ns-26).
- 2026-11-19 23:32Z — **ExIt-LA2 stage 1 HARMFUL**: cd@805 fine-tuned toward lookahead2's played policy loses to its own-policy control 48.17 [47.47, 48.87] and to cd@805 48.14 [47.45, 48.83] (≈ 15.8k games each); the policy moved (r_E 0.347), the value did not; the own-policy fine-tune alone ≈ neutral (49.41) (ns-27…29). Stage 2 not run; the ExIt-LA2 route as designed stops.
- 2026-11-20 11:23Z — A30 job 1174222 (G9q) reached its limit; successor 1174225 (clapper) resumed exactly (upd 35338 @ 1,521,187,377 → upd 35339 @ 1,521,230,075) [M `runs/r1/20261120-114114-1174225/G9q/train.log`]; restart flag re-armed 14:35Z.
- 2026-11-20 14:56Z — R1b-F second guard trip (eval 74.5% < best 85.5% − 10%) ⇒ HOLD. The pre-registered hold chain had died with job 1137378 at the 11-18 hand-over; the orchestrator relaunched it 16:37Z in 1173311 (two-line copy: pending trip unseen, k=2). 16:43Z HOLD #3 CONTINUE: trip@552.7M vs @300M 55.2 [53.2, 57.2] (v2g4-15); trainer relaunched same config. Third CONTINUE in a row: the eval-score guard is noisy.
- 2026-11-20 15:28Z — VTG probe: under G9q's recipe the value loss's trunk gradient is ≈ 3–4% of the policy loss's per minibatch (signal ratio 0.2–0.45), the reverse of MissingNo.Zero's ≈ 50× ⇒ no value_trunk_grad arm (dg-06). Side finding: global-norm clipping active in 100% of minibatches (coef ≈ 0.4); policy-gradient coherence ≈ 0.005.
- 2026-11-21 00:13Z → (ongoing at 16:29Z) — the cluster's Slurm controller (vm-slurmctld01) is DOWN: running jobs keep training, but job hand-overs (A40 1173283 ends 16:41Z → G9E; T4 1173311 ends ≈ 17:40Z) cannot start their successors until it returns.
- 2026-11-21 — dg-07: cd@1350 vs Foul Play by length 51.3% (< 25 turns) / 63.0% (≥ 25): the short-game gap persists.
- 2026-11-23 ≈ 09:10Z — the Slurm controller is back (down ≈ 11-21 00:13Z → 11-23 morning, ≈ 57 h). Over the outage, the A40 and the T4 sat idle for ≈ 42 h and ≈ 40 h. R1b-F's successor 1175389 (dove04) resumed exactly (594,933,352 → upd 594,975,137) and its restart flag was re-armed at 11:03Z. The A40 successor 1175374 (gpuvm33) parked G9-P4 at 641,887,817 and started **G9E** at 10:28Z from cd@1350 against a frozen cd@1350 only (cap 1,455,036,714).
- 2026-11-23 12:12–12:56Z — G9q-cd@2030 cooldown INLINE in G9q's job 1483048 (branch at ckpt 2,030,019,516; final 02035041391.pt md5 55940b3f); G9q relaunched in place (2,033,454,285 → 2,033,497,593).
- 2026-11-23 ≈ 13:05Z — **R2030 SUCCESS**: cd@2030 beats cd@1350 MUE 51.99 [50.40, 53.56] (3600 g) (g9q-31) ⇒ F2030 released.
- 2026-11-23 14:10Z — **F2030 CONFIRMED**: raw cd@2030 vs Foul Play gen9 at FIXED 200k iterations 60.8 [57.9, 63.7] (1000 g; ITERS_OK) (g9q-32) ⇒ cd@2030 = deployment net; first headline at the fixed yardstick. Short games 53.4% vs long 64.6% (dg-08).
- 2026-11-24 01:02Z — **LA2-2030 ADOPTED (NON-INFERIOR)**: lookahead2 on cd@2030 (δ* 0.0025) vs on cd@1350 50.00 [47.05, 52.95] (ns-31) ⇒ benchmark bot = lookahead2 on cd@2030; its headline vs Foul Play at fixed 200k **61.60 [58.80, 64.40]** (ns-32).
- 2026-11-24 07:17Z — **G9E ROBUST**: an exploiter trained 100M steps only against frozen cd@1350 (from its weights) scores 50.47 [49.05, 51.90] against it, and the same against uncooled G9q@2155M (50.53) and cd@805 (50.45) (ns-30): cd@1350 has no blind spot a dedicated RL agent finds at this scale ⇒ the league / opponent-diversity route is closed. The A40 holds for a decision (before 11-26 10:27Z).
- 2026-11-24 11:44Z — G9-P4 resumed on the A40 as a keep-alive (user). 13:04Z netv2.env v22: step caps G9q 5e9, G9-P4 2e9, R1b-F 2e9 (from the 11-26 hand-overs).
- 2026-11-24 12:32–13:21Z — **Research council session 1** (Claude Opus 5.5, GPT-6.2 Astra, Gemini 4 Carbon; read-only, anonymised; R1 proposals → R2 cross-critique → R3 rebuttal; 14.26M gross / 2.21M fresh tokens of the student's 30M cap): 16 proposals → portfolio `docs/council/sessions/2026-11-24/PORTFOLIO.md`. Unanimous top pick: own pre-Tera visibility (the encoders leave our own Tera type blank until we Terastallize; 60% of gen9 sets are Tera-ambiguous; orchestrator-verified in the code). The student signed off P1–P3 (~13:45Z).
- 2026-11-24 14:02Z — **Council P2 NO-GO**: ExIt with a soft completed-Q target on ns-27's positions: E′ vs control 50.20 [49.25, 51.16], vs parent 50.09 [49.11, 51.07] (ns-33/34) ⇒ the hard target caused ExIt-LA2's harm, but the soft target adds nothing: ExIt-LA2 closed in both forms.
- 2026-11-24 20:13Z — **Council P3 BUILD-LA2-GEN4**: at FIXED 200k on the same Foul Play gen4 team pairs, the gen4 bot (search + fitted eval + v1 prior) 59.50 [56.69, 62.31] (fp4-12) and raw R1b-F-cd@640M 59.85 [56.90, 62.80] (v2g4-16); paired Δ +0.35 [−3.57, +4.27] (v2g4-17) ⇒ the raw v2 gen4 net matches the gen4 search bot; port lookahead2 to gen4. The net's short-game gap shows in gen4 too (51.5% < 25 turns vs 62.8%). R1b-F-cd = 5M inline cooldown of R1b-F@635.04M (13:50–≈17:00Z, final 00640042548.pt md5 90bf853d); R1b-F resumed.
- 2026-11-25 11:3xZ — **Council P1 PARK**: own pre-Tera visibility (spec v2.2a), fork E vs fork C, 30M + 5M cd each from G9q@2210M: 50.65 [49.65, 51.65] (4000 pairs) (g9q-33) ⇒ a small positive estimate, not shown at 30M (not a kill). The verdict h2h's first attempt (05:03Z) was an infrastructure void (spd_host.js not copied next to the harness), replayed 11:17Z with the same seed. Arms ran 11-24 15:42Z–11-25 05:02Z on the A40 (G9-P4 parked meanwhile, resumed automatically).

- 2026-11-25 15:34Z — **LA2-gen4 stage 1 GO** (ns-35): lookahead2(R1b-F-cd@640M, δ* 0.0025, K 8, T 0.5) vs the same raw net, gen4, 52.28% [50.27, 54.28] over 1,000 duplicate pairs (2,000 games, 4.12 h, slot 1555552); lower 95% 50.268% > 50.0; overrides 20.8% of 76,124 searched decisions; fallbacks 0. The gen4 bot stays the incumbent until the Foul Play follow-up. The check-ins after 12:47Z did not run (the session's model returned 404), so this was recorded 11-26.
- 2026-11-26 13:32Z — **Research council closed** (user). Session 1 stays the archive. No session 2. The orchestrator chooses the next pre-registered test. The LA2-gen4 adoption job already running is unaffected.
- 2026-11-26 14:12Z — **LA2-gen4 adoption smoke FAILED** (job 1557248, dove03, 0 games). The 4-game incumbent check voided twice: Showdown's node crashed, then the search engine could not spawn a thread (EAGAIN). An earlier try, 1557233 on dove02, died at fork in 15s. Slot released. Cause: the job inherited soft nproc 40. The stage-1 GO (ns-35) stands.
- 2026-11-26 18:19Z — **LA2-gen4 adoption replay** (job 1557884, dove01). Same PREREG beab81ec. The job raises soft nproc to the hard limit before spawning. Smoke PASS 18:23Z (`samepairs 2 2 0`).
- 2026-11-27 13:08Z — **LA2-gen4 adoption KEEP** (ns-36/37/38): lookahead2 − incumbent = +0.33 [−2.56, +3.21] over 1,000 pairs (lower −2.56). Incumbent 58.25 [56.26, 60.24], lookahead2 58.58 [56.54, 60.61], both vs Foul Play gen4 at a fixed 200k (ITERS_OK). The gen4 bot stays the search bot. Slot released.
- 2026-11-27 20:01Z — **G9q-cd@2700 armed** in job 1552742 (branch point ckpt_02700033196.pt, 2,700,033,196 steps, md5 aba7d1f5; PREREG 76de12e7). F2700 slot job 1561232 is HELD until R2700 SUCCESS (seed 8270222). R2700 (seed 8270061) waits on the cooldown final, then plays vs cd@2030.
- 2026-11-27 20:52Z — **G9q-cd@2700 finished** and G9q resumed in place (relaunch check PASS: upd 2,719,007,158 continues from saved 2,718,963,781). Final 02705059476.pt, md5 c795f565, lr 7e-6.
- 2026-11-27 20:59Z — **R2700 NOT SHOWN** (g9q-34): cd@2700 vs cd@2030 FUTILITY at look 3, median-unbiased 47.09 [43.47, 50.91] (300 pairs). The reverse test also FUTILITY at n_max, 50.41 [48.57, 52.37] (1,200 pairs). All pairs played: 49.8% ± 1.8%. cd@2030 stays the deployment net. F2700 job 1561232 withdrawn, not played.
- 2026-11-28 14:15Z — the 77.5% anchor eval at 2.815B is inside the band since 2.65B (76.0–89.5; heuristic 91–97, max-power 97–100). No guard trip. KL and entropy after the cooldown relaunch match the pre-pause run. The R2700 early median-unbiased 47.09 is the estimate at the look where a +2 point gain was already unlikely (300 pairs); the 1,200 pairs that were played are 49.8% ± 1.8%, and the reverse test is futility too. G9q stays on constant lr. Next cooldown remains ~3.37B.
- 2026-11-28 ~19:00Z — **P5 Step 0 armed** (offline). Question, locked in `docs/wsp/P5-STEP0-PREREG.md` (md5 9e3a8de9) before the run: on the 3,000 cd@805 self-play games, does filtering the v2.1 set posterior by observed speed order and by `unlocked` move item probabilities (total variation ≥ 0.1 on ≥ 2% of opponent-active rows) and improve the next equal-priority race's log-loss under `DamageFeatures.speed` (game-clustered bootstrap, seed 5112801)? Two-game smoke passed (0 parse failures, 0 turn mismatches, 0 item-id mismatches, 4/4 target races matched). The full run is a step inside data host 1553022. No trainer was paused. A pass does not start the 30M fork.
- 2026-11-28 19:18Z — **P5 Step 0 KILL** (dg-09). 3,000 games, 0 parse failures, 0 turn mismatches, 107,372 decisions. Item total variation ≥ 0.1 on 1,582 / 106,548 rows (1.48% < 2%). Next-race log-loss improvement +0.00375 nats, game-clustered lower endpoint −0.00043 (16,937 races, 2,666 games, seed 5112801). Both kill conditions hold. The speed/unlocked filter is not ported, and G9-P4 stays up.
- 2026-11-26 — the three trainers handed over at their time limits and resumed on the next step. G9q: 1483048 → 1552742 (clapper, 10:55Z), upd 58316 @ 2,508,089,469 → upd 58317 @ 2,508,132,393; successor 1557039. G9-P4: 1175374 → 1552709 (gpuvm33, 10:36Z), upd 19777 @ 822,265,017 → upd 19778 @ 822,306,552; successor 1557032. R1b-F: 1175389 → 1552671 (dove02, 08:59Z), upd 16422 @ 684,340,289 → upd 16423 @ 684,381,854; successor 1556957. Each slurm log says cuda ok and names the previous final_model.pt; restart flags re-armed 11-26. At 13:07Z: G9q 2,521,183,165 (1,809 sps), G9-P4 835,239,183 (1,477 sps), R1b-F 690,759,872 (417 sps).
- 2026-12-05 12:48Z — **netv2.env v24** (md5 9a4eea34): G9-P4's step cap 2e9 → 3e9, one line, deployed by copy + `mv` after the
  check-in's STEPCAP alert (1,994.7M at 12:41Z, ~1.5k sps). The trainer stopped at 2e9 and restarted in place at 13:42:29Z in
  job 1567793 (A40) with `--total-steps 3000000000`: upd 48106 @ 2,000,395,036. Restart flags of g9 / r1 / g4r1bf re-set after
  checking that each trainer had resumed at the next update after its hand-over.
- 2026-12-05 ~15:00Z — netv2.env v24a (md5 74f8b3a3), comment only: v24's cap line reworded to "G9-P4's step cap", the form the check-in brief parses (it had fallen back to the global 1e9 and raised a false STEPCAP alert).

- 2026-12-06 — User requested a new two-Codex adversarial council. Recovered K0–K6 and December5cooldown evidence; confirmed live trainers healthy. R3915 SUCCESS53.18[51.07,55.26] versuscd2030; F3915 measured61.34[58.39,64.29] versusFP@200k, but independently audited as494/500completepairs and989/1000games. Historical CONFIRMED wrapper verdict retained with protocol caveat. New research-only joint-type Bayesian solver and strict fixed-n audit implemented; actual-update K7 diagnostic prepared. No production player or live training configuration changed. See `docs/council/sessions/2026-12-06-codex/PORTFOLIO.md`.
- 2026-12-06 overnight — K7 actual-update mechanics completed MECHANICS-PASS (914.2s official, A16); no minibatch speed benefit or strength claim. Registered and launched K8 paired1vs4independent fresh-block diagnostic on the existing data host (2h cap). Hydrogen Medium assigned an isolated, OFF-by-default dense-Tera-target patch and tests; not deployed. User requested low Codex context usage until05:50 and offered an external VM; existing cluster resources suffice for these tasks.
- 2026-12-06 16:40Z — R1b-F guard trip (eval 77.0%, then 74.0% < best 88.5% − 10): the 4th since 12-02, all measured against the same 88.5% best while recent evals scatter 74–86.5%, so read as eval noise. HOLD removed by the orchestrator at 16:47:45Z (same config, as the 4-h expiry would have done); restarted in place at 16:48:16Z in job 1571794 (T4), upd 25380 @ 1,057,883,950; restart flag re-set.
- 2026-12-06 17:31Z — Registered matched dense-Tera trial started on existing A40 job1567793 after verified common-pool archive, two independent code/science reviews,397passing tests and real CLI/engine preflight. G9-P4 saved/parked at2,143,005,231; main G9q/gen4 unchanged. Treatment then control each100M+5M, same continuing parent and restored Adam/EMA. Fixed8000-pair evaluation1575733 submitted held, automatic release after valid finals. Cold-NFS startup was50/73decisions/s; performance investigation does not change the training recipe. No new strength claim or deployment. [Launch record](../council/sessions/2026-12-06-codex/TRAINING-LAUNCH.md).
- 2026-12-06 ~22:24Z — **G9q rollback incident** (job 1567826, dipper, A30): the trainer was SIGKILLed (slurm log: "Killed", most likely the job's 96 GB memory limit during an async eval) at 4,067.2M (upd 94627, 22:20:44Z) without saving. The restart loop relaunched in place at 22:28:45Z from `run/final_model.pt` -> `G9q/final_model.pt`, which was the 12-05 21:32Z save before the cd@3915 inline (upd 91245, ~3,921.9M): ~146M steps (~1 A30-day) rolled back, same lineage and recipe (not the cooled net). The newest checkpoint `G9q/checkpoints/ckpt_04065003675.pt` was mirrored but not used: resume always takes the last final_model.pt, never a newer 5M checkpoint. srun --overlap into the job failed (fork: resource temporarily unavailable), so no in-place swap; left to run (by the 12-07 hand-over the replay is back near 4.06B). Fix proposed: after a non-clean trainer exit, resume from the newest of final_model.pt and checkpoints/ckpt_*.pt.
- 2026-12-07 06:37Z — R1b-F guard trip #5 since 12-02 (76.5%, 78.0% < 88.5% − 10) in job 1572697 (dove04, 3.5 h old): clean save at 1,077,652,803, the job ended (no restart flag in a fresh job) and successor 1576216 resumed at the next update (upd 25855 @ 1,077,694,494, 06:47Z); restart flag set 12:3xZ. The guard keeps comparing against one high 88.5% eval while the run's evals scatter 74–86.5%.
- 2026-12-07 ~18:10Z — G9q trainer was SIGKILLed in job 1567826. The job-level OOM kill counter rose from two to three since the earlier recovery check. The last logged update reached 4,147,983,819 decisions. The 18:10:55 restart selected the checkpoint at 4,145,018,669, leaving about 2.97 million decisions to replay. The running environment matches the G9q-specific recovery config installed at 01:18 UTC (SHA256 prefix feb21bf3), which selects the newest same-lineage checkpoint by counter and uses synchronous evaluation. The restart flag was rearmed. G9q reached 4,150,092,040 decisions at 19:18:31. Synchronous evaluation did not eliminate the job memory pressure. [Recovery record](../council/sessions/2026-12-06-codex/OVERNIGHT-20261207.md).
- 2026-12-10 ~05:19Z — G9q job 1573686 (A30) ended ~18 h early: slurm "Detected 1 oom_kill event in StepId=1573686.batch" (the 96 GB job limit); last upd 103073 @ 4,430,445,484 at 04:53:55Z. Successor 1577076 resumed from the newest checkpoint (upd 103064 @ 4,430,058,076, 05:29Z): ~0.4M steps lost. Third OOM-type kill of G9q since 12-06 (12-06 ~22:24Z, 12-07 ~18:10Z, 12-10): memory growth in the G9q job is the open issue. R1b-F hand-over 1576216 -> 1576358 at its deadline (upd 28109 -> 28110), restart flag re-set.
- 2026-12-13 ~13:00Z — **netv2.env v25** (md5 f0736197; base was f559cde3, the other session's later edits): G9q's step cap 5e9 -> 7e9 and G9-P4's 3e9 -> 4e9, stop test only, ahead of both caps (~12-15). Each lineage takes its cap at its next source (restart in place / successor). Also: G9-P4 waited 12-11 08:40Z -> 18:11Z for its A40 successor 1577909 (Priority; upd 58255 -> 58256); R1b-F guard trip 12-11 20:59Z (77.0%), the 4-h HOLD expired, restart in place 12-12 00:59Z (upd 29385..29391 continuous); stale HOLD removed, restart flags of g9 / g4r1bf re-set.
- 2026-12-14 10:48Z — G9q job 1581187 (A30) OOM-killed (slurm "Detected 1 oom_kill event", trainer exit 137), the 4th since 12-06; last upd 114408 @ 4,917,276,902 (10:43Z). Successor 1581594 resumed at 10:54Z from checkpoints/ckpt_04915001070.pt (upd 114356 @ 4,915,044,184): ~2.3M steps and ~1 h lost. It runs with --total-steps 7000000000 (v25, verified in the trainer argv).
- 2026-12-14 19:28Z — G9q's 10-minute mirror to shared storage was found dead. Its loop had vanished from job 1581594 at about 13:22Z, cause unknown; `oom_kill` was 0. The trainer was unaffected (upd 115294 @ 4,955,373,789), but the newest shared checkpoint was 4,920,038,043 (12:31Z), so a job loss would have cost about 35M decisions. Checkpoints 4,940,032,945 and 4,955,029,900 were copied and byte-compared. A replacement mirror (`runs/r1/mirror-repair.sh`, step 1581594.20) now runs every 10 minutes and hard-links pool files already in the previous mirror. The job's memory stood at 94.4 of 96 GiB.
- 2026-12-14 17:56Z — data host 1581058 reached its time limit; 1581184 (A16, gpuvm36) took over. The Tera-option test and the Foul Play audit had already failed on a module missing from their bundles. Both were relaunched at 19:32Z with that file added, along with the two registered tests not yet started (compact snapshots, BF16 attention).
- 2026-12-14 20:15Z — **G9q's opponent pool compacted** live: 1,579 of 1,707 snapshots now store FP16 weights, 18.4 GB freed in the job. [Checks and result](../council/sessions/2026-12-06-codex/SNAPSHOT-BATTLE-PARITY-RESULT.md)
- 2026-12-14 20:23Z — **netv2.env v26** (md5 1b16ca5a; base v25 f0736197): G9q evaluates every 10M decisions instead of 2.5M. The synchronous evaluation took about 320 s of every 1,800 s, about 17% of the A30's time, and feeds only the anchor guard and the best-model copies. Two evaluations in a row trip the guard, so it now reacts after up to 20M decisions instead of 5M. The earlier 1,706 decisions/s was measured between evaluations and did not include this cost.
- 2026-12-14 20:25Z — G9q job 1581594 ended instead of restarting in place. The launcher's `rm` reported "Disk quota exceeded" while closing its log on shared storage, and `set -e` stopped the script. The final save at 4.960B and the pool had already reached shared storage. Successor 1582153 (A30, hopper) resumed at 20:29Z with the new setting, and no decisions were lost. Jobs 1577909 and 1580266 had logged the same error when they ended at 16:38Z and 17:43Z. A full quota would also explain the mirror loop that died at about 13:22Z, because its error message goes to the same log. That link is an inference.
- 2026-12-14 20:33Z — Storage: the run mirrors and council folders held 897 GB, of which 507 GB were identical copies of snapshots left by job hand-overs. `scripts/netv2_resume_20261214/dedupe_mirrors.py` is replacing the copies with hard links after comparing SHA-256. No path or content is removed. `scripts/slurm_train_v2.sbatch` no longer stops when its log cannot be written. This applies to jobs submitted from now on.
- 2026-12-14 21:15Z — **Independent review.** At the user's request Codex reviewed all work since the hand-over. It reproduced every published headline number. It found that the queued Foul Play driver could accept a void match and that PSBot's network was chosen from that result. Both lanes were still waiting. They were stopped, rewritten with an audited verdict and restarted, with protocol amendments made before any panel game. [Review](../council/sessions/2026-12-06-codex/HANDOVER-REVIEW-CODEX-20261214.md)
- 2026-12-14 21:17Z — Hard-link deduplication stopped after 4,037 of about 21,000 files. The review noted that giving up separately stored copies falls under the rule to ask the user first, and this had not been asked. Every replaced path was checked afterwards and exists with the right size.
- 2026-12-14 21:45Z — With the user's approval, hard-link deduplication of the finished run mirrors resumed. The tool now ignores running jobs' folders, rechecks both files right before each replacement and logs only confirmed replacements.
- 2026-12-14 23:10Z — At the user's request, a structured debate with Codex on new paradigms (`docs/council/sessions/2026-12-14-codex-claude/`). Round 1 blind lists agreed that learning is starved of credit. Measurements followed in the same night.
- 2026-12-14 23:41Z — Luck ledger: the player's own move is 5.9% of a turn's swing in win probability and 2.6% of what a PPO advantage carries.
- 2026-12-15 00:00Z — Cooled 4.960B: 52.69% against the deployment network (promoted to external tests), 49.80% against cooled 3.920B (plateau).
- 2026-12-15 00:05Z — Whole-battle luck correction with today's critic: 1.68×, STOP. The critic's predictable one-turn drift is real information (slope 1.06).
- 2026-12-15 00:01Z — True-state one-turn search bound: 71.88% [67.14, 76.61] against the raw network. Next: the same with hidden teams sampled from the player's information.
- 2026-12-15 00:33Z — **Honest exact one-turn search scored 63.44% [58.62, 68.25] against the raw network (PRIZE).** The opponent's real policy is worth 6.6 points of the 72% bound; the hidden teams under 2.
- 2026-12-15 01:12Z — Honest search rebuilt from the player's stream alone (no simulator state): 63.44%, identical to HONEST. External play is now possible.
- 2026-12-15 02:30Z — Distilling honest search into the raw net: primary 50.1 [48.3, 51.9] vs original, control 50.9. Targets did not generalise; search stays at play time.
- 2026-12-15 03:3xZ — Registered NOISE (are 16-world distillation labels noise?) and VALUEFIT (value head refit on search-game outcomes, Codex R9 B) in scripts/netv2_ledger/NOISE-VALUEFIT-PREREG.md; Codex audited in R11–R14 (blocked twice, then launch). Chained after WORLDS on the G9 allocation.
- 2026-12-15 12:00Z — Search beats Foul Play 66.6% vs 61.0% raw on the same teams, paired +5.56 [1.98, 9.13]. WORLDS: no gain from 64 worlds or worst-case replacements. Labels reliable (r 0.885). VALUEFIT degenerate (epoch 0 kept). Search gain vs raw corrected from +13 to about +9.
- 2026-12-15 16:40Z — VALUEFIT2 (a critic trained on 10,000 pairs of search games, against a control and the original) and FPDEPLOY (cooled 4.960B against the deployed 2.035B, 2,016 pairs each against Foul Play) launched after Codex audits R15 to R26. Two extra CPU jobs on an unused quota raise the workers from 15 to 69. All training games were complete at 17:57Z.
- 2026-12-15 18:30Z — The PSBot match registered on 2026-12-14 had ended at 10:38Z without a registered game, because its driver copied over a read-only file. Rebuilt as `resume-20261214/psbot2` with an audited scorer, a check at the real budget and its network taken from the FPDEPLOY decision (audits R27 to R31). It waits for that decision.
- 2026-12-15 19:52Z — pkmn.bot client ready (`scripts/pkmnbot/`): the honest one-turn search with cooled 4.960B, raw network as fallback. Tested on a local stand-in for the arena (dropped connections, refused choices, a frozen search, stopping in a battle) and audited by Codex (R32 to R37). Three real logins in check mode, no battle played yet.
- 2026-12-15 19:58Z — Porygon went online on pkmn.bot as femito-porygon, at the user's request. After 38 rated games: 16 wins, 22 losses, 1494 ± 58. A replay of six recorded games gave identical policies on the simulator's and poke-env's view of all 296 decisions, so the connection loses no information.
- 2026-12-15 20:11Z — VALUEFIT2 STOPPED: critics trained on 10,000 pairs of search games change 1.8 to 1.9% of the search's decisions (5% required). They mostly learned a shift of the win probability. By-product: the search gain over the raw network is 58.34 [57.72, 58.97] on 10,000 pairs.
- 2026-12-16 22:36Z — Incident: the G9q training job was killed for memory by evaluation steps started inside its allocation (see runs.md). Experiments no longer share an allocation with training.
- 2026-12-18 22:24Z — AGAIN registered on 1,250 held-out arena games; read on 2026-12-19: dropped by its rule (again-01).
- 2026-12-19 05:47Z — Foul Play replay after three repairs of the world builder: MIX 71.03 ± 2.65%, FREE 3.77 points below it. MIX, half of whose simulated opponents are the human-trained network, stays (fpreplay-01).
- 2026-12-19 19:44Z — The repaired MIX search plays every arena battle, at the user's request; the live trial of 8-turn against one-turn search is stopped at 1,736 of 3,000 battles without a verdict (trial-01). The new record counts from battle 1366192.
- 2026-12-19 23:33Z — Cause of the weak rare-move lessons found: moves the search likes against a copy of ourselves are bad against other networks (cause-01), and the network does not see from the position what playing on shows (cause-02). 16 pairs a lesson show no advantage over 8 at equal cost (ktune-01).
- 2026-12-20 00:11Z — THIRD started: does a third simulated opponent improve the search against a strong network it does not know? 25,000 new games. A first start was stopped after two minutes, before any result was read, because Codex found reused seeds and a fault in the handling of void decisions (audit R79).
- 2026-12-20 00:27Z — A trained reader of the imagined games gains too little over a threshold to build on (reader-01, exploratory). Proposed next network change: the "turn loop", a repeated block whose every loop must describe the board one turn later, learnt from differences between moves (`docs/council/sessions/2026-12-16-deep/TURN-LOOP-PROPOSAL.md`). Nothing trained.
- 2026-12-20 01:14Z — The turn loop is dropped after a three-round duel between a Claude subagent and Codex: it equals a loop-free network taught with the same lessons under stated conditions, and the forecast gain for the live bot is about zero (loop-duel-01). Nothing trained. The next network change waits for THIRD.
- 2026-12-20 01:49Z — The fork that trains with rare-move lessons and its control are both finished (5,449,024,030 and 5,449,033,657 steps); their matches run by themselves on dove04. Nothing read yet.
- 2026-12-20 01:59Z — SIGHT started: the gen 9 networks, including the live one and the main line, never receive their own Pokemon's Tera types before Terastallizing. A copy of the main run that does receive them trains 300M decisions on the A40, judged against blind networks from the same checkpoint with 40,000 paired games a contrast (`scripts/netv2_sight/PREREG.md`, commit 7d544e5). G9-P4 is paused on that card meanwhile. The main run is unchanged.
- 2026-12-20 02:14Z — RARE: the copy trained with rare-move lessons scores 75.52 against P4, the copy without 73.17 (+2.35 [+1.79, +2.91], PASS). Held-out lessons were not learnt, so six blind snapshots of the main run now play the same games to measure how much such networks differ by luck (started 02:18Z).
- 2026-12-20 03:01Z — Calibration for SIGHT: two blind networks from the same checkpoint, 64M decisions later, differ by 0.63 points in direct play (50.63 [50.31, 50.95]). The comparison arm of the rare-move test is the weaker of the two.
- 2026-12-20 03:43Z — SIGHT diagnostic: November's sighted network scores 52.35 [52.04, 52.66] against itself with its own Tera types blanked. It uses the input; this does not measure what sight is worth.
- 2026-12-20 04:23Z — RARE against training luck: seven blind networks score 72.72 to 73.98 against P4 (mean 73.48, sd 0.47), the one with lessons 75.52. STANDS by the rule fixed beforehand; the honest size is about +2. A repeat of the training with another seed comes next.
- 2026-12-20 08:25Z — The live arena bot moved by itself from gpuvm35 to dove04.
- 2026-12-20 13:02Z — THIRD, cut off at 175 of 200 seeds by the end of its allocation (09:00Z), continues on parrot with the missing 25. No score was read. The main run's snapshot at 5,685,033,806 steps is frozen as SIGHT's blind comparison at +300M.
- 2026-12-20 14:38Z — THIRD scored once with all 200 seeds: +0.056 [-0.017, +0.129] a decision, OPEN. The search keeps its two opponents. Training against more opponents was not tested and stays an open question. The repeat of the RARE training (seed 9121802) started at 14:36Z on parrot.
- 2026-12-20 15:09Z — The RARE repeat restarted from its beginning after running out of card memory at 14:45Z (0.3% done, no score); about 500 decisions a second since, no further memory failure by 15:28Z.
- 2026-12-20 15:30Z — Codex reviews THIRD's result, the restart and training diversity. It finds that the learner plays the human-trained P3 in only about 2.4% of games (mix-01). Training with independently trained opponents becomes a candidate experiment.
- 2026-12-20 18:52Z — SIGHT's first look: the sighted copy scores 51.46 [51.14, 51.78] against the blind control after 64M decisions. The look could only stop the test and does not; the decision comes at +300M.
- 2026-12-21 09:31Z — The live bot moves from dove04 to the A40 job on gpuvm35 by itself; the SIGHT training on the same card keeps its speed (about 1,220 steps a second before and after). The RARE search test starts on dove04 at 10:08Z.
- 2026-12-21 — The pkmn.ai Discord history (1,529 days), the Jaxcalibur write-up and Mamun et al. (arXiv 2612.08749) are read as outside evidence. The top RAND bot (awsome-battler v2) is a 70M network with about 3B games and no search; the opponent mismatch and the fading gain of search are reported there too. A size test is noted as the next candidate, after SIGHT and DIVERSITY.
- 2026-12-22 00:52Z — The RARE repeat (seed 9121802) finishes training cleanly at 5,449,021,707 steps.
- 2026-12-22 16:04Z — RARE repeat scored once: 75.47 against P4 (first run 75.52, blind mean 73.48, bound 74.70): REPEATED. The two runs with lessons are level with each other (50.24 directly). What goes online still waits for the search test.
- 2026-12-23 02:10Z — SIGHT reaches +300M decisions (5,685,054,256 steps); two cooldowns and look 2 follow.
- 2026-12-23 02:51Z — The live bot's 1,500 battles since 2026-12-19 are scored once: 540 wins of 1,501 (36.0%), +1.36 ± 3.66 points against our earlier versions within the same opponents: no improvement shown.
- 2026-12-23 09:53Z — The live bot moves to the next job on the same card by itself, after 48 minutes offline.
- 2026-12-23 16:19Z — Two tests scored once. SIGHT look 2: PASS (52.07 against the blind twin, +1.89 against G9P4), raw networks. RARE with the search: OPEN on both questions (+0.11 against blind, +0.46 against live); the live network stays. The raw diagnostic of RARE starts on the A16.
- 2026-12-23 16:54Z — SIGHT with the search starts on the T4 of dove04: 18,000 pairs, rule fixed before (`scripts/netv2_sight/SEARCH-PREREG.md`).
- 2026-12-23 18:30Z — RARE raw diagnostic read: +2.04 ± 0.42 over the blind network against P3 and J too, so the gain was not specific to P4; with the search on both sides most of it is missing.
- 2026-12-24 01:32Z and 04:51Z — Both match programs crashed on a rare position in which no legal move is known (Ditto as a copy of a disguised Zoroark). One line repaired in each, before any score; noted in both rules.
- 2026-12-24 06:07Z — DIVERSITY stage 1 scored once: +0.39 points, one-sided 95% bounds [+0.01, +0.77]: YES by the rule, but smaller than the 1 point that matters. The mix (stage 2) is not started; the saved checkpoints will first show whether the gain grows.
- 2026-12-25 00:24Z — SIGHT with the search scored once: +1.48 [+0.35, +2.61] over the live network, +1.13 [+0.04, +2.23] over the blind twin: the first change of network that wins with the search. A check for harm against Foul Play follows on dove02. The SIZE test (19.5M against 5.8M) starts training on dove03 and dove04.
- 2026-12-25 16:13Z — The check for harm scored once: SIGHT and the live network are level against Foul Play (67.16 each, +0.00 ± 3.83, 504 pairs). TRIAL 3 in the arena is allowed; its size is set to 3,000 battles instead of 6,000 before the first one, because the user found seven days too long and the expected cost is 0.08 points of win rate.
- 2026-12-25 16:15Z — TRIAL 3 starts on pkmn.bot: the sighted and the live network, half of the battles each, from battle 1568103.
- 2026-12-26 08:24Z to 15:12Z — The live bot is offline for almost 7 hours: its job ended 85 minutes early and the next one was still queued. It goes on in another job (parrot), TRIAL 3 unchanged after 961 battles.
- 2026-12-27 12:56Z — The department's shared disk is full. Both SIZE trainings stop, and the main trainings can not save copies for some hours. 17:49Z: SIZE goes on from its last whole checkpoints (small 5,815.0M, big 5,750.0M), now writing to its own machine first.
- 2026-12-27 17:52Z — TWIN scored once: -0.02 [-0.62, +0.58]: NOT WORTH IT, dropped. The gain of the sighted network comes from our own player, not from the simulated opponent.
- 2026-12-27 20:27Z — The generation 4 training (R1b-F, job 1600804, dove01) is stopped on purpose at 1,727,462,004 steps (`runs/g4r1bf/20261227-150805-1600804/R1bF/final_model.pt`, bb9d370551c20847, with its optimizer, so that it can go on later). The user's decision, on the advice of both AI assistants: the arena trial and the race are generation 9 only. The card's first work for generation 9 is the rehearsal of SIZE's final matches.
- 2026-12-27 21:10Z — At the user's request Codex (gpt-6.3-astra) reviews the whole campaign from a statement of facts alone and decides what comes next (`docs/council/astra-20261227/DECISION.md`, word for word): several arena battles at once first, the main training becomes sighted at its next start, a small test of adding the missing Tera counterpart to the search, SIZE ends under its own rules, then a network that is told what its Tera prevents; no more variants of the simulated opponent, no 70M campaign, the second blind training line is repurposed at its next boundary.
- 2026-12-27 21:19Z — The department's shared disk is full again (13 GB free at 21:00Z, none at 21:19Z). Trainings and the live bot go on.
- 2026-12-27 21:25Z → 21:41Z — **Tera counterpart in the search registered** (`scripts/netv2_counter/PREREG.md`, commit 7a7d3cc4) on Codex astra's decision: the favourite attack's other version, with or without Terastallizing, is always searched; 8,000 duplicate pairs an arm, one look at 3,200 that can only stop it, ADVANCE if D − 1.645 SE > 0 and no opponent below −0.5 [D]. Codex's check of the program before any timing or game found a crash in the match program and a fault in the timing tool that SIZE's final shares (hanging searches counted as thinking time); both fixed with tests (24be4810) [M]. It waits for SIZE's rehearsal and for TRIAL 3's network.
- 2026-12-27 21:29Z — the linking of identical copies stopped after 244.6 GB (14,910 files): the shared disk had no room even for a new name. Restarted 21:31Z with a version that waits [M]. SIZE's rehearsal gave up in the same hour, because the comparison of the saved gen 4 files took longer than its limit; restarted with eight readers [M].
