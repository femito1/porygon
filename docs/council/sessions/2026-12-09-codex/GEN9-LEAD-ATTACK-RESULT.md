# Gen 9 lead attack choice

The mixture missed the advancement gate on 512 fresh lead duels. Its
selection differed from the modal-set forecast in **11 of 512 matchups**.
Both simulator forecasts improved the immediate HP score over the fixed
attack heuristic on the held-out simulator rolls.

| Comparison | Mean paired score gain | Ordinary 95% interval |
| --- | ---: | ---: |
| Mixture over modal set | −0.00009 | −0.00093 to +0.00076 |
| Mixture over heuristic | +0.00969 | +0.00503 to +0.01436 |
| Modal set over heuristic | +0.00978 | +0.00507 to +0.01449 |

The modal forecast changed 84 heuristic choices. In a descriptive
breakdown, the held-out score improved on 61 of those roots, fell on 17,
and tied on six. The single-set selection requires fewer simulated
branches than the mixture. The result supports testing that simpler
intervention with actual policy choices before paying for additional
hypotheses. The payoff here is scaled HP difference after one turn in a
lead duel. Terminal game strength remains unmeasured.

The first attempt stopped after 53 completed roots when Ditto copied
moves in an order different from the library's. The repaired run
matched available moves from the focal request and submitted candidate
moves by ID. An incident replay confirmed the original intended attack.
The repaired full run used the registered seeds and all 512 roots.

[Protocol and repair](GEN9-LEAD-ATTACK-PREREG.md) · [Raw evidence](evidence/gen9-lead-attack)

Reproduce with `python -m scripts.netv2_early_turn.score_lead_attack_choice`
and the archived `choices.jsonl.gz` path.
