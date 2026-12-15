# DEEP screen: launch record (2026-12-15)

- 22:21Z: five arms, 64 shards of 10 seat-swapped pairs each, registered (`DEEP-REGISTRATION.sha256` lists every file) and started on dove02, dove04, hopper and gpuvm33.
- 22:22Z to 22:26Z: 23 to 28 processes did not fit on a T4 (15 GB). The shards that ran out of memory on dove02 and dove04 were thrown away unscored, and both lanes were restarted with at most 15 processes on
  the card and the rest on the CPU. Only `deep_worker.sh` changed; a failing shard is now handed back, and a worker stops after three in a row. The registration file was written again for this one file.
  One shard (BASE-2) had finished before; its result was not looked at and it stays valid, because the playing code is the same.
- Audits by Codex before the launch: R38, R39 and R39b in `../2026-12-14-codex-claude/rounds/`. The two items of R39b (an expired Wish, one turn too few after a replacement) were fixed before the launch and
  checked with the validators, but Codex has not looked at those two fixes again.
