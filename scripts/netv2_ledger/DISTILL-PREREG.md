# Can the network learn what honest one-turn search knows?

Honest exact one-turn search scored 63.44% [58.62, 68.25] against its own raw network. Expert iteration failed here before
with lookahead2 as the teacher, which was worth about +1 point. This asks whether a teacher worth 13 points transfers to the raw network.

**Labels** (labels.py, seeds 8266410 to 8266417, 100 games each): raw self-play of the live G9q network (4.970B) at temperature 0.5. Every
joint decision of each side with at least two moves of prior at least 1% (at most 6, by prior) is searched honestly as in HONEST,
16 worlds. The games are never changed by the search. Leaks closed since HONEST: unrevealed moves start with full PP, HP is the public
percentage, a carried choice lock is removed when the sampled item is not a Choice item. Shard 7 is held out.

**Fine-tuning** (distill.py): 4 epochs, Adam 2e-5, batch 256, cross-entropy to the target plus squared error to the original critic value.
Target: the network's own temperature-1 policy, with the menu's mass redistributed in proportion to prior × exp((Q − max Q) / beta).
Arms: beta 0.02 (primary), beta 0.05, and a control with beta 1e9 (target = its own policy).

**Test** (h2h.py): each fine-tuned raw network against the original raw network, temperature 0.5, 1,000 seat-swapped pairs on shared teams
and battle seeds: seed 8266500 (primary), 8266501 (beta 0.05), 8266502 (control).

**Rule on the primary.** TRANSFERS if at least 52% with a 95% lower bound above 50%: the teacher is strong enough to drive training,
and the next step is putting it inside the training loop. DEAD if the upper bound is below 51%. OPEN otherwise. The control must be inside
[48, 52]; if not, the pipeline itself moves strength and the arms are read against the control.

## Amendment, 2026-12-15, before any label was read

After Codex's audit (rounds/R7-codex.md) the first collection was stopped after about 20 minutes, unread, and deleted. Changes: a fork whose
candidate move the simulator rejected, or whose world kept part of the true team (Illusion, a name or species missing from the library), no longer
yields a value, and its root is dropped (counted by reason). Continuation draws are keyed by game, side, decision and world and shared by sibling moves.
h2h.py draws each physical seat's action from the same uniform at the same request in both games of a pair. Seeds and every rule are unchanged.
