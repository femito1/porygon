# Early knockouts before a selected move against Foul Play

Porygon's active was knocked out before attempting a selected move in
**26 of 48 games** through turn 15, versus **27 of 48** for Foul Play.
The paired difference was −2.08 percentage points with a 95% interval
of −14.57 to +10.40 points. The event was common for both bots in this
collection.

| Through turn 15 | Porygon | Foul Play |
|---|---:|---:|
| Selected moves | 577 | 576 |
| Direct knockouts before the selected move was attempted | 36 | 44 |
| Games with at least one such knockout | 26 | 27 |
| Games with the first Pokémon to faint | 27 | 15 |
| Games won after at least one such knockout | 12 | 7 |

Six games had no faint through turn 15. Porygon took a direct knockout before
acting in all six of its losses before turn 25. It also won 12 of the
26 games in which it took one of those knockouts. These associations
come from one small matchup sample.

## The value of a free entry

The original logs also support a separate retrospective comparison.
When the focal side fainted before its selected move and then picked a
replacement, replay the same position and opposing order with that
replacement switched in immediately. Use the original simulator RNG
state and measure HP after the entry and attack sequence.

The comparison resolved for **33 of Porygon's 36 cases**. In 31 the
replacement had more HP after the free entry, and in two it had the
same HP. The median difference was **41.7% of the replacement's maximum
HP**. In nine cases the replacement would itself have fainted if sent
in immediately. The three other cases involved a simultaneous opposing
replacement or a terminal knockout. For Foul Play the comparison
resolved in 40 of 44 cases, with 36 higher, three equal, and one lower
after the free entry.

This replay deliberately selects observed knockouts and uses the actual
later replacement. It measures an entry cost for the recorded opposing
order and damage roll. A controlled fixture shows how that cost can be
large enough to change the winner. The next strength test should choose
the replacement and trigger from the pre-action observation, sample
opponent replies on fresh roots, and score both branches to terminal.
One candidate test would compare Lookahead2's value on the forced-switch
request with its estimate after applying a frozen first-person
replacement policy. Averaging the same policy over compatible worlds
avoids choosing a replacement with access to hidden information.

## Audit

The cooled 2.035B raw policy played fixed 200k-iteration Foul Play in
24 mirrored Gen 9 random-battle pairs. The separate four-game smoke
passed before the primary. The final run took 33 minutes 46 seconds
on six CPU cores, including setup and smoke. Setup retries addressed a
stalled library pre-read and the launcher process limit before any
games started. The registered seeds and benchmark policies were used
for all accepted records.

All 52 games were reproduced locally from accepted orders. Both audits
matched byte for byte, including terminal turns, outcomes, participants
and team swaps. The iteration checker verified 202 smoke decisions and
1,993 primary decisions.

Run the recount with
`python -m scripts.netv2_early_turn.early_ko BLOCK RESIM --pairs 24`
using the archived primary block directory and compressed
`resim.jsonl.gz`. Pipe the output of `probe_requests.py` with the
archived input and resimulation files into `node probe.js SHOWDOWN`
to regenerate the entry comparisons from the pinned build.

[Registered collection protocol](../../../../scripts/netv2_early_turn/FOUL-PLAY-EARLY-KO-PREREG.md)
· [Controlled fixture](../../../../scripts/netv2_early_turn/test_free_entry.js)
· [Recorded orders, exact replays, and entry probes](evidence/early-fp-knockouts)
