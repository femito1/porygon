# Two refinements of honest one-turn search, on 640 fresh team pairs (registered 2026-12-15, before any game)

Network: the live G9q net 4.970B (sha256 8e110c66…), as in HONEST. Every arm plays the raw network, temperature 0.5, honest worlds
(not `--import`), 16 shards × 40 pairs, seeds **8266700 + k** for k = 0…15. All arms play the same team pairs, and the comparisons are paired by
(shard, pair) (`SHARDS=16 compare.py`).

Arms:
- **BASE**: HONEST as registered (16 worlds, uniform opponent replacements).
- **MINREP**: `--minrep`. When a fork reaches an opponent's forced switch, it is copied once per legal replacement (same dice), and the fork is
  worth the copy with the lowest critic value for us. That is a rational replacement by our own critic, with no model of any particular opponent.
  Proposed by Codex in R9 (a frozen-policy replacement); this is the honest version that needs no opponent-side view.
- **W64**: `--universes 64`.

Rule, for each of MINREP and W64 against BASE (paired difference, 95% interval):
- ADOPT if the lower bound is above 0.
- DROP if the upper bound is below +1.5.
- OPEN otherwise.
Forecasts: Codex (R9) +1.5 for a better replacement rule; Claude +1.0 for MINREP and +1.0 for W64. BASE vs raw is reported as a
replication of HONEST (63.4).
