# DISTILL2: the network memorises the search, it does not learn from it (2026-12-16)

Rules: `scripts/netv2_distill2/PREREG.md`. 239 label shards, 210,637 training positions; teacher: 32 worlds, 4 turns, simulated opponent = our own network.

**Match**, student (all weights, 1e-4; best of four recipes on files 320-329) against parent, both raw, 2,000 pairs: **49.60 [48.35, 50.85]**. Upper bound below 51: **DEAD** by the rule.
On files 330-339 the cross-entropy got worse (gap closed: -24%), so labels of this kind are also reported as not generalising.

**Control, added after the result** (`scripts/netv2_distill2/control.py`), because a broken trainer would look the same. Gain = expected Q of the student's play minus the parent's, as a share of what is possible:

| student | 15 of the training shards | held out 330-339 |
|---|---|---|
| all weights 3e-5 | 29.4% | 2.5% |
| all weights 1e-4 (the one that played) | 43.5% | 3.2% |
| head + last block 1e-4 | 14.5% | 1.6% |
| all weights 1e-4, at most 40 shards | 47.1% | 1.3% |
| 4,060 positions, 60 epochs | 65.5% | 0.7% |

The trainer works: it fits what it is shown. Hardly any of it carries over to new positions, and about six times the data moved that only from 1.3% to 3.2%.
Not shown: that no amount of data, other teacher or other architecture would do it. The labels also carry the opponent assumption that PERSONA found to be poor.
