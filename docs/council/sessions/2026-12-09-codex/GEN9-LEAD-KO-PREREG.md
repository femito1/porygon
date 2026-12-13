# Gen 9 lead knockout forecast

Measure the value of averaging complete opposing sets when forecasting a
knockout or a lost lead in the first joint move. Use 512 fresh team pairs
from seed 8264871 and the same pinned simulator build as the Sash probe.
Use only the first generated Pokémon on each side, no switching and no
Tera. Both sides use the deterministic attack chooser from the Sash probe.
The opponent breaks ties by move ID so set library ordering cannot change
its orders.

Construct hypotheses from the opposing lead's announced species, level,
gender and shiny flag. Keep the focal Pokémon fixed and retain only
hypotheses that reproduce the focal player's initial simulator transcript.
This can condition on revealed effects such as weather and item disclosures.
The opponent's true hidden set is used for the outcome labels only.

Compare the most frequent compatible set, a mixture weighted by the
library's unconditional counts, and a mixture weighted by lead counts with
the existing 0.01 smoothing. Simulate eight rolls per hypothesis pooled
into a predicted probability of each lead fainting. Use eight disjoint
rolls from the true matchup for the outcome label. Report coverage and
Brier loss by original matchup. Report the fraction of covered matchups in
which averaging sets moves either forecast by at least 0.20. The eight
smoke roots at indices 512 to 519 are excluded.

The primary comparison is the unconditional mixture versus the single set.
It advances if coverage is at least 95%, the mean Brier reduction across
the two events is at least 0.005, and the ordinary 95% interval across
matched roots excludes zero. Treat the lead weighted mixture as secondary.
This compares an explicit modal set baseline and weighted simulator
forecasts in a controlled opening. Neither is the deployed policy's
decision rule.
