# Early-turn continuation mechanics spike

`clone.js` captures the actual Showdown serialization plus both existing client-stream prefixes. Restore creates
fresh first-person trackers from their own prefixes, restores the simulator and rebinds its request callbacks.
This is a research helper; it does not collect a dataset, choose candidate actions or run a policy.

Run the mechanical gate with the exact intended simulator build:

```sh
PORYGON_PS=/path/to/pinned/showdown node scripts/netv2_early_turn/test_clone.js
```

The test compares an original turn-five battle and a restored clone through a terminal outcome, checking both
private streams, requests, encoded own-side observations, masks and legal choices after every decision round.
It also checks root isolation, reproducible reseeding and acceptance of every legal root action. Log timestamps
are fixed in the test only. The full simulator JSON is privileged and must never enter an actor's inputs.

Local gate: PASS with Showdown source `7b02eb39878f4b486f658a752b38c161379bd352`, turn five to terminal turn46,
50 decision rounds and26 accepted forced legal root actions; a separately reseeded pair also matched through
terminal turn47 across53 decision rounds. A second live clone remained unchanged while another branch advanced.
The same final gate also passed on the cluster's frozen November build
`a78551b070769eb22e5261bb220d21153bf5788c` at2026-12-06 18:18UTC, with identical terminal
turn/round/action counts. The actual runtime-build manifest was verified first. The isolated
existing-datahost step took1.85seconds including that check; it used no new GPU allocation.
Source`d2a231a`, frozen-fastenv source`8755af2`; [captured evidence](../../docs/council/sessions/2026-12-06-codex/evidence/early-turn-clone-gate.json).

`pilot.py` uses the clone helper to compare a sampled focal action with the strongest different
action under its legal policy logits. The Node host holds the private simulator state and sends
each actor only its encoded first-person observations. `audit.py` checks completeness and reports
paired terminal scores by original battle and turn. [Current protocol](PILOT-V2-PREREG.md).

```sh
PYTHONPATH=src PORYGON_PS=/path/to/pinned/showdown python scripts/netv2_early_turn/pilot.py \
  --focal /path/to/focal.pt --opponent /path/to/opponent.pt \
  --seed 8264704 --games 100 --replicates 8 --batch 32 --out pilot.jsonl
python scripts/netv2_early_turn/audit.py pilot.jsonl
```

The pinned runtime passed two identical repeats with one original battle and 12 continuations.
A separate ten-game check against the cooled incumbent completed 120 continuations in 43.63 seconds.
The first registered run used seed 8264703 and failed on a hidden-trap switch. Reproduce that
run from commit `3fdcf4f` and its [original protocol](PILOT-PREREG.md). The revised run keeps the
terminal score after a confirmed corrected-request retry and uses fresh seed 8264704.
[Execution record](../../docs/council/sessions/2026-12-06-codex/EARLY-TURN-PILOT.md).

## Actual Lookahead2 proposals

Run the turn-5 mode from the repository root with the pinned gen9 engine,
simulator and checkpoint paths. The production chooser receives only its
first-person transcript and the root's legal command mapping.

```sh
PORYGON_GEN=9 PYTHONPATH=/path/to/gen9-engine:src:. python -m scripts.netv2_early_turn.pilot \
  --lookahead --leaf-device cuda --focal /path/to/cd2030.pt --opponent /path/to/continuing-g9q.pt \
  --seed 8264833 --games 600 --replicates 8 --batch 32 --out pilot-lookahead.jsonl
python scripts/netv2_early_turn/audit.py pilot-lookahead.jsonl
```

`test_clone.js --search-fixture` emits a turn-5 focal transcript after
verifying that changing an unrevealed opponent's item preserves the payload.
Use `python -m scripts.netv2_early_turn.check_search_replay FIXTURE CHECKPOINT`
to compare the replay with poke-env's live message handler. Both routes
execute the actual search. [Registered trial](TURN5-LOOKAHEAD-PREREG.md).

## Early knockouts against Foul Play

The benchmark capture uses Showdown's accepted orders to reconstruct both
views and check every early knockout label against the exact replay. The
collection pilot counts direct knockouts before a selected move can be
attempted. [Protocol](FOUL-PLAY-EARLY-KO-PREREG.md).

`PORYGON_PS=/path/to/pinned/showdown node scripts/netv2_early_turn/test_free_entry.js`
checks the proposed matched-replacement comparison. In a controlled battle,
Lapras survives after a free entry and wins. Switching it in a turn earlier
exposes it to an extra Earthquake and loses. The fixture shows how preventing
an immediate knockout can give up the winning line.
