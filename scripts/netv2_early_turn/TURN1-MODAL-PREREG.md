# Turn-one modal forecast terminal continuation pilot

Test whether the cheaper lead forecast can improve a real policy's
opening decision. Use 512 fresh Gen 9 random battles from seed 8264876,
G9q cooldown at 2,035,041,391 decisions as the focal player, and the
frozen G9q checkpoint at 3,935,015,913 decisions as the opponent.
Keep the rollout temperature at 0.5. Use the pinned November simulator
and v2 actor used for the earlier continuation trials.

At the first joint turn-one request, compare the sampled action, if it
is a normal move, with the highest-logit different normal move. Use the
focal player's own lead and the modal compatible opposing set in the
existing set library. Compatibility requires the focal opening log
and legal move information, ignoring request serialization, timestamps
and the team size in the artificial duel. Forecast eight first joint
moves in the lead-only simulator, with the opposing move chosen by the
fixed attack rule. Change the sampled action only when the alternative
improves mean scaled HP difference by at least 0.025. The selector cannot
read the opponent's real set or choice. Ineligible, unmatched and
unmoved openings keep the sampled action.

On each changed root, simulate eight full-game continuation pairs on the
complete teams. Resample the opponent's root action from its frozen policy
once per replicate and share it across both branches. Share the simulator
seed and subsequent policy RNG streams within each pair. Average terminal
score differences across branches within each original, then across all
512 originals, including zero differences for unchanged openings. A tie
scores 0.5. Report the ordinary 95% interval across original battles.

Advance to a fresh external-opponent test if mean gain is at least one
percentage point and the interval's lower bound is above zero. Stop this
version if the upper bound is below one point. Otherwise classify the
pilot as inconclusive. The findings cover one opening choice against a
frozen G9q opponent. The in-allocation smoke uses 24 original games,
two replicates, and seed 8264875. It must complete and include at least
one override. Exclude it from the primary.
