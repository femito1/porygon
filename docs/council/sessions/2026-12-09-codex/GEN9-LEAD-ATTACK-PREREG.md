# Gen 9 lead attack choice

Test whether the better knockout forecast carries over to choosing between
two legal moves. Reuse the controlled, lead-only matchup and public
compatibility check from the knockout forecast, with 512 fresh roots from
seed 8264872. The two focal candidates are the highest and second-highest
moves under the fixed Sash-probe heuristic, ordinary moves only. The opposing
lead follows the same heuristic with move ID tie order.

Value a joint turn as half of one plus the focal remaining HP fraction minus
the opposing remaining HP fraction. Select the best of the two focal moves
using the mean from four simulator rolls in the modal compatible set or from
the count-weighted means across all compatible sets. Both rankers break
ties toward the heuristic's first move. Score both selections and the
heuristic's first move on a disjoint panel of four paired outcome rolls
from the true matchup. Do not read the outcome panel during selection.

The primary effect is mixture minus modal in score units, one mean per
original matchup and an ordinary 95% interval. One-move and unsupported
roots contribute zero difference. Also report both rankers against the raw
heuristic, and how often the two rankers disagree. Advance to a full-battle
move selection pilot if the primary mean is at least 0.005, its lower bound
exceeds zero, and the mixture's mean versus the heuristic exceeds zero.
This test's payoff is immediate HP swing in a controlled lead duel. It
provides no direct terminal win-rate estimate.

## Transport repair before scoring

The first attempt stopped at matchup 53 because Ditto copied the same
moves in a different slot order in the real matchup and the set library.
Both arms now submit the intended moves by ID. A hypothesis must also
match the legal move list in the focal player's own request, ignoring
slot order. After the incident reproduction, rerun the full fixed seed
set with the original candidates, estimand, and advancement gate. The
incomplete attempt is excluded from scoring.
