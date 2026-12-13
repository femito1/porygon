# Gen 9 Focus Sash turn-one mechanics

The lead prior improved item prediction on 4,096 generated teams, with
Focus Sash the largest contributor. Measure how often this item actually
changes the first joint move in fresh simulated battles before modifying
a policy.

Generate 2,048 pairs of Gen 9 random teams on the pinned PSBot benchmark
Showdown build, using independent seed streams for each team and the simulator
from seed 8264870. Each side selects a legal move by base power, accuracy,
STAB and type effectiveness against the publicly announced lead. Break
ties by request order. Use ordinary moves, with no switches or Tera.
This simple chooser is a mechanics probe and differs from Porygon's policy.

For every lead that starts with Focus Sash, replay the same orders and seed
with that lead's item removed. Record how often Sash activates, the lead
survives the round while its counterpart faints, and the surviving lead uses
a move while its counterpart does not. Also count cases where removing Sash
changes whether the opposing lead faints. The unit is the original team pair.
Report incidence across all leads and counts conditional on a Sash lead.
Retain all generated pairs. The smoke requires a known knockout to leave
the Sash target alive and able to move, with the no-item target fainted.

This isolates the effect of the actual item with the same orders. It does
not measure how accurately a policy forecasts a knockout, whether switching
is better, or full-game strength.
