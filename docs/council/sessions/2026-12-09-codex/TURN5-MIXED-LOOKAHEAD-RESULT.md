# Turn-five mixed Lookahead2 result

**Stop this rule under the registered threshold.** The mixed gate's
estimated terminal-score effect was **−0.27 percentage points**
relative to the incumbent pure gate, with a paired 95% interval of
**−0.74 to +0.20**. The upper bound is below the registered +0.50-point
threshold for external validation. The interval includes zero.

All 600 fresh Gen 9 originals reached an eligible joint request on
turn five. The strategy supported multiple threshold-clearing actions at
109 roots. Its draws changed an action at 82 roots, on 251 of 4,800
replicates (5.23%). Accounting for all 600 originals, including zeros
for unchanged draws, the primary effect is 13 fewer wins across 4,800
paired draws. The 251 changed draws yielded 118 incumbent wins and 105
mixed wins across 502 terminal continuations.

The comparison used the frozen 2.035B focal and 3.935B opponent
checkpoints. After the paired turn-five choice, both sides played raw
at temperature 0.5. This measures a single turn-five intervention against
the specified frozen opponent. The result leaves full-game performance
against Foul Play and Jaxcalibur open.

The registered run took 26 minutes 52 seconds on an existing four-core
SLURM step with an A16 for leaf scoring. That includes input verification
and the separate 32-game engineering smoke. A staging attempt failed
before any games because the driver link was missing. The completed run
used the registered code and seeds after that link was restored.
The primary finished with
zero search fallbacks, zero root traps, and zero failed trajectories.
The simulator recorded 18 choice rejections in originals and 14 in
continuations. The two production audits reproduce byte for byte.
The independent recount reconstructs every mixed draw and both branches'
root seeds and checks the terminal score and decision.

[Registered protocol](../../../../scripts/netv2_early_turn/TURN5-MIXED-LOOKAHEAD-PREREG.md)
· [Paired records and replay checks](evidence/turn5-mixed-lookahead)
