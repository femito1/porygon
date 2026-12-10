# Turn-five ranker recovery

The registered run at commit `8c28eee` completed its training cohort and
attempted every primary continuation. Three continuations at primary root
`314:5` failed after four policy rejections. Each reproduction selected the
bench Reuniclus by name while Showdown matched the active transformed Ditto
first. The other 29 continuations of that root reached a terminal result.
The original failing records are retained in `primary-failed.jsonl.gz`
(SHA256 `9d25ecd07ea7a5360ff9f9688c76d5d95d494ed840faef6605830238657f152f`).

The simulator host repair retries this specific name rejection once using
the intended bench slot from the player's request. It keeps the same
policy choice and the other player's committed action. A real simulator
fixture checks the transformed-active collision and root-trap handling.

Replay the original 32-game batch containing battle 314 with the registered
seed and restore all 32 continuations for root `314:5`. Require exact equality
for the original trajectory record, root record, and each previously
successful continuation record. Replace only the three failed records,
requiring matching legal orders and simulator seeds plus terminal results.
Run the original completeness audit on the merged file. If any check fails,
the primary evidence remains incomplete. Use the untouched registered shift
seed with the repaired choice transport. Apply the same estimator and gate
to the recovered data, reporting the original failure alongside the result.
