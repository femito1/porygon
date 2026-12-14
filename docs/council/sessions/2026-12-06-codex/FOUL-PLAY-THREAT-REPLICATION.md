# The knockout forecast replicated on fresh Foul Play games

64 fresh mirrored team pairs (128 games) against Foul Play at 200k
iterations, 1,464 ordinary moves, 111 of them lost to a direct knockout
before the move was attempted. All 128 battles replayed exactly.

| Registered comparison | AUC | Difference | Paired 95% interval | Rule | Outcome |
|---|---|---:|---:|---|---|
| Largest plausible threat vs lower HP | 0.864 vs 0.733 | +0.131 | +0.066 to +0.190 | at least +0.05, lower bound above 0 | Confirmed |
| Reply-weighted with Tera vs largest threat | 0.914 vs 0.864 | +0.050 | +0.022 to +0.083 | at least +0.02, lower bound above 0 | Supported |

Adding possible Tera types lowered the Brier score by 0.0017 (0.0000 to
0.0040). Both discovery AUCs were higher (0.921 and 0.974), as expected for
a score chosen on those games. At the fixed 0.75 threshold the simple
forecast flagged 149 moves and caught 78 of the 111 knockouts.

Porygon lost a selected move this way in 71 games and Foul Play in 58. The
difference of +10.2 points has an interval of −0.8 to +21.1.

**What it is worth:** the network can see these knockouts coming from its
own view. Acting on that has not paid so far. Preventing them with priority
or Tera moved terminal score by +0.17 points (−0.11 to +0.46), and the
learned switch rule by +0.04 (−0.44 to +0.52). The forecast is a diagnostic,
not a playing-strength gain.

The first collection timed out while archiving and was replayed in full.
The first audit failed on a module missing from its bundle. The second audit
added that file and changed nothing else.

[Forecast protocol](../../../../scripts/netv2_early_turn/FOUL-PLAY-KO-FORECAST-PREREG.md)
· [Reply protocol](../../../../scripts/netv2_early_turn/REPLY-THREAT-PREREG.md)
· [Evidence](evidence/early-fp-threat-replication)
