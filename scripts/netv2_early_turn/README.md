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
This does not establish compatibility with the
cluster's frozen November build; that build needs the same gate before any collection.

Still required for an early-turn pilot: select100 original battle IDs before outcomes, capture the first joint
normal-move request at public turns5/10/15 before either choice, retain early endings/ineligible roots, and propose
alternatives from legal own-side observations only. Continue every branch to a terminal outcome with separately
seeded frozen policies and simulator RNG; pair seeds across actions and cluster uncertainty by original battle.
Do not use ExIt's after-game outcome filtering or treat its lossy `dump.js` conversion state as a restorable clone.
Private-world action rankings remain an oracle diagnostic until a legal decision rule passes held-out games.
