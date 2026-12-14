# Staying in versus switching to the same replacement

Run 240 fresh Gen 9 originals using seed 8264884. Both frozen networks
use raw temperature 0.5. Use the cooled focal checkpoint at 2,035,041,391
decisions and the continuing opponent at 3,935,015,913 decisions, with
the pinned November Showdown build. Use one existing four-core CPU step.

At the first eligible joint request among turns 5, 10, and 15, the
focal active's encoded HP fraction must be at most 0.35, the focal
policy's ordinary sampled order must be an attack or status move
without Tera, and a switch must be legal in its view. Choose the
highest-logit legal switch, breaking ties by action index. These
conditions use only the focal request and observation, before either
order or the resulting damage. If no request qualifies, the game
contributes zero to the overall contrast.

For each eligible original, draw eight opposing orders from the frozen
opponent's own observation. Pair each order with a simulator seed and
the two continuation policy streams. Copy the same draw into both arms.

- **Stay** plays the raw move. If the current active faints and its
  forced replacement request arises on that turn, choose the previously
  selected switch target when available.
- **Switch** sends in the target immediately. If the simulator confirms
  trapping, use the frozen policy on the corrected request and retain
  the pair.

After the intervention, use the two frozen policies until the terminal
result. Retain all branches, including instances where the active
survives, a replacement is unavailable, or a branch ends immediately.
Audit every terminal record, root simulator seed pairing, the first
eligible request, the requested replacements, and the trap count.

The primary estimate is stay minus switch in terminal score, averaging
replicates within each original before forming a 95% normal interval over
240 originals. A tie scores 0.5. Advance the better arm to independent
external testing if the absolute mean is at least 0.75 percentage points
and the interval excludes zero. Otherwise the pilot leaves the action
choice unresolved. Report the selected-root effect and actual use of the
planned replacement descriptively. The comparison estimates the two
specified intervention rules against a frozen opponent.

The separate cluster engineering smoke uses 32 originals, four
replicates and seed 8264885. Require terminal traces and at least one
actual use of the planned entry. A local smoke can use the 605M model
and seed 8264883. Engineering results are excluded from the primary.
