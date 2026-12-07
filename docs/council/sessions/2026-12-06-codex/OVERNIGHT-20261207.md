# Overnight runs, 2026-12-07

The independent turn-5 replication is running on two CPU cores in data host
job1566900. It uses 600 fresh original battles, seed 8264706, eight paired
continuations per root, and a three-hour cap. The original pilot estimated
+3.16 points at turn 5 and the interval included zero. The larger run fixes
turn 5 as the single primary comparison before collection, with turns 10 and
15 descriptive. It uses the same frozen within-family matchup.
[Protocol](../../../../scripts/netv2_early_turn/TURN5-REPLICATION.md).

The canonical run is
`/vol/bitbucket/fr1226/porygon-ws-netv2/council/early-turn-replication-20261207`.
Its cluster-side driver verifies provenance and writes the audit and terminal
status. Launcher PID3121231. Tera treatment and the gen4 lineage continue in
their original allocations.

## G9q recovery

At about 22:28 UTC on December 6, G9q restarted from a stale final after the
job hit its 96 GiB memory limit. A read-only cgroup check recorded two OOM
kills and a peak at the limit. The final pre-kill trainer update reached
4,067,967,589 decisions, and an asynchronous evaluator was running. The
latest completed checkpoint contained 4,065,003,675 decisions, finite model
weights, Adam and EMA. Its identity matched the node-local copy. By 01:12
UTC the stale replay had reached only 3.938 billion decisions.

The patched G9q environment ranks same-lineage checkpoints and finals by
their decision counters, preserving an explicit initial handover. It uses
synchronous evaluation for G9q to avoid concurrent evaluation load.
The environment checks passed 849 assertions. A focused comparison checked
that only the resume path and evaluator mode differ in G9q and that a later
graceful final takes priority. The verified checkpoint, original config and
rollback replay are retained. The in-place launcher requested a graceful
restart of the verified owned trainer in existing job1567826.
[Launcher, config hashes, and replication evidence](evidence/overnight-20261207.json).

Synchronous evaluation may pause training longer at evaluation points.
Memory pressure during a complete evaluation still needs to be checked.

At 01:19:02 UTC G9q completed update 94,577 at 4,065,046,435 decisions
[M]. The recovery helper confirmed the selected checkpoint and rearmed
the normal restart flag. This avoided replaying another 126.7 million
decisions relative to the replay at the time of the restart.

## Results checked at 12:47 UTC

The independent replication completed 600 originals and 28,416 full
continuations in 7,094.9 seconds [M]. A local rerun of the strict audit
matched the cluster audit, and the frozen source and protocol hashes
matched. The registered primary estimate at turn 5 was −0.32 percentage
points, 95% interval [−2.31, +1.67], from 600 eligible originals [D].
The positive exploratory estimate did not repeat. This is an
inconclusive directional result under the registered rule. The turn 10
and 15 descriptive estimates were −1.38 and −1.58 points, respectively.
There were 96 confirmed root-trap trajectories across nine original
positions, all retained as registered.
[Audit, manifest and raw-log checksum](evidence/early-turn-replication-20261207.json).

G9q completed its first synchronous evaluation at 01:48:30. The 320-second
evaluation scored 86.5% against the training anchor at 4,067,538,312
decisions. By 12:47 it reached 4,121,814,329 with no guard marker. Treatment
DTE reached 3,998,604,410, an increase of 63,588,497 over its frozen parent.
Its 8,000-pair treatment-versus-control job remains held for both finals.
