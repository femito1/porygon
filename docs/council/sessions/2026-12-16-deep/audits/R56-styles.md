# R56: Codex on STYLE (does an opponent have a style that shows within a game?)

2026-12-17, before any test game was collected. Its text, then my check of each claim.

Fix collection and scoring before opening the test. The advertised `-m` entry points resolve to the existing `scripts/netv2_style.py` (measured module resolution), blocking both commands. [collect.py:3](scripts/netv2_style/collect.py:3) · [fit.py:5](scripts/netv2_style/fit.py:5)

- **Timing and censoring.** Synthetic `ANSWER₁, ANSWER₂, Protect` labels Protect twice. Eleven intervening packets or a flinch yield zero labels (measured). Prefix replay keeps the current order out of observations, but duplicate labels feed it into later updates. Three successful worlds out of eight drop the request (computed). Report omissions by cause and opponent. [evidence.py:30](scripts/netv2_evidence/evidence.py:30) · [replies.py:27](scripts/netv2_ledger/replies.py:27) · [collect.py:33](scripts/netv2_style/collect.py:33) · [host.js:169](scripts/netv2_ledger/host.js:169)

- **Folding and floor.** With three equiprobable unseen switches and one move, squaring probabilities after folding predicts 90% switch versus 75% before folding (computed). Menus `{A,B}` and `{C}` score 1.05 total probability (measured). An all-world miss with ten options costs 5.30 nats under every style (computed), diluting gains and supplying zero update. Tilt before folding, smooth per world with an explicit OTHER outcome, and report misses. [collect.py:44](scripts/netv2_style/collect.py:44) · [fit.py:60](scripts/netv2_style/fit.py:60) · [fit.py:79](scripts/netv2_style/fit.py:79)

- **History and padding.** A singleton Agility activates `repeat` at the next scored request (measured). Dropped requests leave stale `last`, and identical move names across Pokémon count as repeats (computed). The current label enters `hit` only. An absent padded world has zero weight (measured). [collect.py:54](scripts/netv2_style/collect.py:54) · [fit.py:46](scripts/netv2_style/fit.py:46)

- **Inference and fit.** `running()` has the correct sign and normalization. Two equal particles assigning .9 and .1 to each observed order give .50 then .82 (measured). A persistent hidden set produces exactly that gain with identical policies. Learnt versus crowd isolates posterior reweighting, so add a team-only control before attributing gain to style. The game-marginal objective is appropriate, but 64 draws miss a 1%-prior region 53% of the time, biasing negative log likelihood upward. A feature constant within every menu retains width .223 (computed), even with zero evidence for training spread. Check evaluation particle effective sample size and seed sensitivity. [fit.py:79](scripts/netv2_style/fit.py:79) · [fit.py:94](scripts/netv2_style/fit.py:94) · [fit.py:162](scripts/netv2_style/fit.py:162)

- **Decision and families.** Baseline, crowd, learnt losses of 1, .97991, .97990 yield +2.01% total and +0.001% adaptive (computed). With a tight total interval, SEARCH passes on negligible adaptation. Cheapest stronger gate uses the existing paired bootstrap and requires a positive lower bound against the static comparator selected on fit data. Five aliases among six equally represented bots supply 83% of pooled games (computed). Hold out whole families, report family-level results, and retain the cross-family match. [PREREG.md:12](scripts/netv2_style/PREREG.md:12) · [fit.py:156](scripts/netv2_style/fit.py:156)

Test games stayed unopened. Actual censoring, support, family membership, checkpoint compatibility, and fit convergence remain unverified.

## My check

| claim | finding |
|---|---|
| the module name resolves to `scripts/netv2_style.py` | right in the repository, not in the cluster copy (it lacks that file); folder renamed |
| one order labels two requests | right, measured on 6 x 25 games: 59 of 5,434 requests (1.1%); each order now belongs to the later answer only. The same reader served EVIDENCE: measured by scoring it again without the 59 of 3,836 positions concerned (`scripts/netv2_evidence/doubled.py`): next order +1.83% [1.42, 2.25] instead of +1.85% [1.45, 2.26], later moves +6.56% instead of +6.53%; the result stands |
| flinches, full paralysis etc. give no label | right and unavoidable; about 20% of requests show no order |
| folding unseen switches before the tilt | right, and it would have biased `sharpness` and `human`; one row per Pokemon now |
| the 5% floor is not normalised | right, small; spread per team now, with 2% for orders no team could give |
| dropped requests leave a stale last order | right, about 0.5% of requests; `repeat` now needs adjacent requests |
| the same move name on two Pokemon counts as a repeat | possible only after a faint or a drag; left |
| a persistent hidden set can pass as style | plausible, not shown; a limit, as it is equally useful for prediction |
| 64 draws bias the fit | right in direction; it makes the fitted spread too narrow, so against finding styles; left |
| a pass with no learning in the game | right; rule tightened |
| versions of one bot are not independent | right; families left out whole |

The fitter on orders drawn from a known truth (200 old games, 40 steps): without any style, learnt -0.32% [-0.67, +0.08]; with one style per game (spread 0.5), learnt +13.3% [8.7, 17.7], of which learning +10.3%. With that spread some
games ended on fewer than 7 of 1,024 styles, so 4,096 are used.
