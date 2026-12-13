# Opening attack menu on the frozen Gen 9 policy

The 2.035B G9q cooldown policy sampled a normal move with another normal
move available in **177 of 256 fresh six-Pokémon battles (69.1%)**.
It sampled 69 switches and 10 Tera moves. This measures the reach of a
proposal restricted to normal moves. It measures neither how often a
forecast would change the chosen move nor a win-rate effect.

The check used seed 8264873, raw temperature 0.5, the pinned November
simulator, and one CPU in Slurm step `1581058.2`. The focal network and
the simulator build passed checksum checks. The code reads only the
focal first-person observation and legal mask at the initial request.

The next controlled strength test can compare the sampled normal move and
one modal-set proposal on fresh first turns where this menu is available.
Use paired continuations with the 2.035B checkpoint and a frozen opponent;
keep other openings in the denominator with zero observed intervention.
The [turn-five continuation harness](../../../../scripts/netv2_early_turn/README.md)
already supplies paired seeds, terminal outcomes and audit checks.
The attack intervention needs to preserve the real opening and submit
each move by its intended ID, including copied moves after Transform.

[Lead attack decision study](GEN9-LEAD-ATTACK-RESULT.md) · [Cluster receipt](evidence/gen9-opening-menu)
