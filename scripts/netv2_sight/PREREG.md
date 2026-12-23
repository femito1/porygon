# SIGHT: does our gen 9 network get stronger when it is told its own Tera types? (rule fixed 2026-12-20, before the first training step and before any game)

## Question
Our gen 9 networks (spec v2.1) do not receive their own Pokemon's Tera types until after Terastallizing. Does a copy of the main run that receives them (spec v2.2a) become stronger than the same run left blind?

November's test (P1: 30M + 5M cooldown from 2.210B, 4,000 pairs) gave 50.65 [49.65, 51.65]: open. This is the longer, more precise repeat that P1's own verdict asked for.

## Arms (run_sight.sh)
- **Start, all arms:** S = the main run's checkpoint at 5,385,020,676 steps (sha 90743d7fd5803e2a), with its optimizer and counters, and the pinned pool of that moment (council/rare-20261218/POOL_MANIFEST.txt).
- **SIGHT:** S + `--own-tera-visible`. Code tree-2e03cc6, unchanged: the files that passed P1's Stage 0 (300 battles, 0 mismatches). Recipe, card (A40) and seed 9121801 are those of BLIND-64. Old pool networks keep their blind inputs.
- **BLIND-64:** the control arm of the rare-move test (rare coefficient 0), final at 5,449,033,657 steps. Already trained.
- **BLIND-300:** the main run itself, which goes on blind: its first checkpoint at or above S + 300M (5,685,020,676).
- Trainer differences between SIGHT and the blind arms: options that are off by default, and BLIND-64's monitor of the rare pairs, which adds nothing to the loss. BLIND-300 ran on another card (A30) with 28 simulator workers instead of 8 and kept its anchor evaluations. SIGHT is interrupted and resumed when jobs change over.

## Matches
In-process simulator, raw networks at temperature 0.5, duplicate pairs (same teams, sides swapped), November sets, per-side inputs (council/p1-tera/h2h/spd_h2h_tera.py). **40,000 pairs per contrast** (standard error about 0.16 points). Seeds: base 9122001 for look 1, 9122002 for look 2, 9122003 for the calibration.

| | contrast | when | use |
|---|---|---|---|
| look 1 | SIGHT at +64M vs BLIND-64, both uncooled | about 12-20 evening | futility only |
| look 2a | SIGHT at +300M vs BLIND-300, both cooled 5M (learning rate to x0.1, entropy floor 0.35) | about 12-23 | decision |
| look 2b | both cooled networks vs the newest human-trained G9P4 checkpoint, the same seeds | with 2a | decision |
| calibration | BLIND-64 vs the main run's snapshot nearest 5.449B | any time | size of run-to-run noise |

## Rule
- **Look 1.** Upper bound below 50.5: stop, sight does not help an already trained network. Otherwise continue to +300M. No success can be declared here.
- **Look 2.** PASS if the lower bound of 2a is above 50.5 AND the lower bound of (SIGHT - BLIND) in 2b is above 0. NO if the upper bound of 2a is below 50.5. Anything else: OPEN, and the network does not go online.
- The intervals cover luck in games and teams, not the luck of training. The calibration shows how far two blind runs from the same start drift apart. If that drift exceeds 0.5 points, 2a must beat 50 + that drift instead of 50.5.
- **PASS does not put the network online by itself.** Our live search already knows the real types through its simulator, so the gain there can be smaller. Next would be: search with the SIGHT network vs search with the BLIND network against Foul Play and G9P4, under its own rule.
- A guard trip or a third trainer crash ends the test without a verdict (FAILED). More than 1% void pairs: that contrast is replayed on new seeds.

## Diagnostic (explains, decides nothing)
P1's sighted network against itself with (a) its own types hidden (v2.1 view) and (b) its own types replaced by other types that the same set can have. It shows whether 30M steps were enough to learn to use the input at all.

## Added 2026-12-20 02:10Z, before any registered game
The matches are played by `eval.sh` and `arm_eval.sh` (dove04, after the rare-move matches). The calibration uses the main run's checkpoint at 5,450,042,276 steps. Diagnostic (a), types hidden, is `h2h_hidden.py`, 40,000 pairs, seed base 9122004;
(b), types replaced, is not built yet. Shards of 400 pairs; a contrast is scored once, when all 100 are there. An eight-pair trial of the scripts on other seeds (773, 774) only checked that they run. Nothing above is changed.

## Calibration, scored 2026-12-20 03:01Z
The main run's 5.450B snapshot against BLIND-64, both blind and from the same start: **50.63 [50.31, 50.95]**, 40,000 pairs, 0 voids. The drift is above 0.5, so by the rule the lower bound of look 2a must be above **50.63**. Look 1 is unchanged.

## Diagnostic (a), scored 2026-12-20 03:43Z, decides nothing
P1's sighted network against itself with its own types hidden: **52.35 [52.04, 52.66]**, 40,000 pairs, 0 voids. It does use the input. It was trained with the types, so part of the 2.35 points can be the harm of taking away what it relies on; this is not the gain from sight.

## BLIND-300 frozen, 2026-12-20 13:02Z, before any look 2 game
`council/sight-20261220/blind-300.pt` = the main run's checkpoint at 5,685,033,806 steps (the first at or above S + 300M), sha 52f7aa82512e8deb. Still to be cooled 5M, like SIGHT.

## Look 1, scored 2026-12-20 18:52Z
SIGHT at 5,449,030,731 steps (sha 0f7685eb9b957788) against BLIND-64, both uncooled: **51.46 [51.14, 51.78]**, 40,000 pairs, 0 voids. The upper bound is not below 50.5, so by the rule training **continues** to +300M. This look cannot declare a success. BLIND-64 was also the weaker of the two blind networks in the calibration (50.63 for the other one), so part of the 1.46 points can be luck of training.

## Look 2 set up, 2026-12-23 02:25Z, before any look 2 game
- SIGHT reached +300M: `sight-300.pt`, 5,685,054,256 steps, sha a99f350ed3659e31. Its 5M cooldown is running; BLIND-300's follows on the same card.
- The human-trained opponent of look 2b is frozen: `g9p4.pt` = G9P4 at 3,290,021,680 steps, sha b585f6a0914aa997, the newest checkpoint there is.
- The matches are played by `arm2_eval.sh` with `eval.sh` unchanged, on an A16 that trains nothing, as soon as each cooled network is published. A 16-pair trial on that card with the trial seed 773 only checked that the code runs there.
- The rule stands: PASS needs the lower bound of 2a above **50.63** (the calibration's drift) and the lower bound of (SIGHT - BLIND) in 2b above 0.
