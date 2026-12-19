# AGAIN · Follow-up search falls below the threshold

**DROP.** Searching our next simulated move changed the current pick in 11.0% of positions. The new picks gained **+0.036 hundredths of a win per decision**, with a 95% interval of **−0.032 to +0.095**. The upper bound stayed below the preregistered +0.27 threshold, so this version does not advance to a timed implementation or match. [Preregistration](../../../../scripts/netv2_again/PREREG.md)

| Simulated follow-up | Gain from changing the current pick | Gain with the correction used as measured | Picks changed |
|---|---:|---:|---:|
| 16-world, four-turn search | +0.036 [−0.032, +0.095] | −0.151 [−0.250, −0.054] | 11.0% |
| Network's favourite move | +0.002 [−0.008, +0.017] | −0.047 [−0.095, −0.002] | 1.2% |

Gain is in hundredths of a win per decision. The main analysis shrank the correction by a factor estimated on other games. The observed factor for the search was 0.297. Searching the follow-up improved the simulated value of the original pick by +0.434 [+0.329, +0.545], while using the correction directly to change the current pick reduced the held-out score.

The scorer accepted 1,243 of 1,250 registered arena games. Seven had too few worlds for the root search. All four world batches were complete for the measured positions, so the missing-world sensitivity bounds equalled the main interval. The inner search fell back to the raw network draw an average of 0.31 times per measured position across its continuation trials.

The experiment searched only our next decision, using a smaller search than the live bot. It estimated gains with the shared critic and simulated opponent, so the result has no direct match win-rate interpretation. The Foul Play replay also used a different setup from the simulated match behind the +0.27 threshold. [Foul Play replay](FREE-RESULT.md)

Slurm step `1581184.71` completed at 09:56 UTC on 19 December. The frozen launcher checked the input hash before starting and before scoring. The registered scorer's output is in `council/again-20261218/main/score.txt` on the cluster. [Scorer audit](audits/R77-again-review.md)
