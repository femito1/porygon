# Early knockouts before a selected move against Foul Play

Collect 24 fresh mirrored team pairs (48 games) in Gen 9 random battles.
Use cooled G9q at 2,035,041,391 decisions at temperature 0.5. Disable
Lookahead2 by setting its margin to infinity, matching the raw arm of
the earlier 200k-iteration Foul Play comparison. Use team seed tag
8264882 and the same version, fixed iteration schedule, and duplicate
server as that comparison. A separate engineering smoke uses two
pairs and tag 8264881. Use three local battle slots, six available
CPU cores and no additional GPU allocation.

Enable Showdown's native challenge logs in these benchmark processes.
Reproduce each complete game from its accepted orders with the same
Showdown build. Verify exact protocol replay, participants, server and
client terminal turns, outcomes, both ordered team swaps, and opponent
iteration budgets. All planned games must pass. Archive the exact
inputs and outcomes. The smoke checks engineering and stays out of
the primary sample.

Count both sides' ordinary selected moves through public turn 15.
Label a direct knockout before an attempted action when the opposing
active moves and causes lethal direct damage, the focal active faints,
and no focal move or inability to act preceded the hit. Exclude moves
with indirect lethal damage and forced switches from this label.
Report event counts, the fraction of all games containing an event,
first-faint counts, and final wins and losses in event games. The paired
interval is over mirror-averaged within-game differences between seats.
The event-to-outcome association is descriptive. Use this collection to
decide if the feature occurs often enough to test in a larger panel.

## Candidate intervention for a separate trial

Compare switching early with accepting a probable knockout and bringing
in the same replacement for free. Select positions using information
available before either order and choose the replacement using only
the focal observation. Hold simulator seeds and the opposing initial
order fixed between branches. Evaluate all continuations to terminal,
including branches where the active survives and branches where the
switch-in is hit. Then test the complete rule against external opponents.
This compares two ways of getting the replacement in. A tactic that just
postpones a loss earns zero terminal improvement. Use an independently
frozen sample to validate any learned score or trigger.
