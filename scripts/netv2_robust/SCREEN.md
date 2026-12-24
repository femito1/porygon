# ROBUST screen — should we distrust a gain against just one simulated opponent?

Fixed before opening any THIRD rows for this screen. Exploratory even on the second half. THIRD's published results across both halves are known.
Numbers marked C come from THIRD. E covers choices and assumptions for this screen, including thresholds and constants in the rule.

## Moves

Use THIRD's saved menu in its original order. The reference move f has the largest prior p. For each candidate x and simulated opponent j (S or P4), let dⱼ(x) = qⱼ(x) − qⱼ(f).
Choose the largest score, breaking all ties by menu order.

    score(x) = (dₛ(x) + dₚ₄(x)) / 2 + 0.01 × ln(p(x)) − c × |dₛ(x) − dₚ₄(x)|

The prior coefficient is C. Try c ∈ {0, ⅛, ¼, ½} (E). At ½ we use the smaller gain. Subtracting the favourite removes differences in how easy the opponents are to beat.
At zero the rule is the live mean plus log prior with a constant subtracted. The saved means are rounded to 4 decimals and use up to 64 worlds each, whereas the recorded live-style M2 pick pooled the first 32 per opponent (C, `../netv2_third/measure.py:22–36,68–85`).
Neither the individual values nor the surviving counts are saved on scored rows. Use equal opponent weights for every c. Report zero's mismatch with recorded M2.
Comparing the penalty to recorded M2 directly would mix a change of rule with extra worlds. Ignore the third simulator's values.

## Sample and score

Use only THIRD's final 200 files, 125 games each (C, `../netv2_third/PREREG.md:5–24`). Check names, configuration, network hashes, unique games and end records.
Seeds 5001–5100 choose c. Seeds 5101–5200 judge only that choice against zero, once, after selection (E). No reshuffle. A game can supply at most one searched decision.
Count voids and errors separately. Use every same or split row with both means present for the whole menu. Never prune the menu to actions with outcomes.

For an unchanged pick the difference is known to be zero. For a change with both endings recorded, take the mean paired win difference (penalty minus zero, draws half) using only common endings against the judge, `k % 4 != 0` (C, `../netv2_third/score.py:26–42`).
Multiply by 100 for points per 100 games after **one** searched decision. Give decisions equal weight.

Primary statistic D (E) is the contribution of observable changes per eligible decision. Divide the sum of observed differences by **all** eligible decisions. This is what we could gain if we reverted to zero whenever the change lacks evidence. That fallback uses knowledge unavailable in play.
Also give the mean over covered decisions alone, coverage overall and among changed picks, and the full range if every missing change were worth −100 or +100 points. Voids and missing means are outside this range.

For the interval (E), let sᵢ be seed i's sum of observed differences, nᵢ its eligible count, G the number of seeds, N their total eligible count.
Use SE = √(G/(G−1) × Σᵢ(sᵢ − D × nᵢ)²) / N and report D ± 1.984 × SE (two-sided 95%, 99 degrees of freedom). This groups all games of a seed together.

## Spending rule (E)

Select the positive c with largest D on the first half, ties to smaller c. Even if all lose, score that one challenger once on the second half.
Only prepare a fresh confirmation if the second half has all of the following.

- D ≥ +0.05 points and D − 1.290 × SE > 0 (one-sided 90% screen).
- At least half of changes covered, at least one change and at least 95% of searched decisions eligible.

Otherwise stop. This is a budget decision. A small or poorly observed benefit may be missed. The threshold would correspond to roughly a point per game if effects added over about 20 searched decisions (E, motivation in `../netv2_third/RESULT.md:21–25`). Additivity is unknown.

## Limitations

Only moves chosen by a THIRD arm were played out, and only when arms split. Missing changes are selected by the same noisy search scores used here. A safe favourite rejected by all arms might rescue a bad search or forfeit a real gain. The bias can go either way. High overall coverage can hide very low coverage of changes. The interval measures sampling uncertainty for the observable contribution only.

The judge G9P4 descends from P4 and trained against it (C, `../netv2_third/PREREG.md:35`). This may favour trusting P4 over penalising disagreement, or favour the penalty if the judge learnt P4's weaknesses. The two means also differ through world sampling noise. Later moves use raw policies. No conclusion here establishes whole-game or arena strength.
