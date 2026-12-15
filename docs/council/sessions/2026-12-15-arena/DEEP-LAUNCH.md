# DEEP screen: launch record (2026-12-15)

- 22:21Z: five arms, 64 shards of 10 seat-swapped pairs each, registered (`DEEP-REGISTRATION.sha256` lists every file) and started on dove02, dove04, hopper and gpuvm33.
- 22:22Z to 22:26Z: 23 to 28 processes did not fit on a T4 (15 GB). The shards that ran out of memory on dove02 and dove04 were thrown away unscored, and both lanes were restarted with at most 15 processes on
  the card and the rest on the CPU. Only `deep_worker.sh` changed; a failing shard is now handed back, and a worker stops after three in a row. The registration file was written again for this one file.
  One shard (BASE-2) had finished before; its result was not looked at and it stays valid, because the playing code is the same.
- Audits by Codex before the launch: R38, R39 and R39b in `../2026-12-14-codex-claude/rounds/`. The two items of R39b (an expired Wish, one turn too few after a replacement) were fixed before the launch and
  checked with the validators, but Codex has not looked at those two fixes again.
- 22:37Z: second change of `deep_worker.sh` only. dove02's job limit of 48 GB killed workers, and D4 and D8 are too slow without a graphics card: now 15 GPU and 5 CPU workers per T4 machine, CPU workers take
  only BASE and D1. Hopper's job had ended with 12 unfinished claims; they were freed, and 12 CPU workers on dipper took its place. Registration file written again for this file.
- 23:00Z: 5 GPU workers added on gpuvm36.
- Known fault, found 23:35Z while the screen ran and NOT changed in it: if the Pokemon that used Wish has switched out, the rebuilt battle crashes and the raw network moves instead (a few positions in 12 of the
  first 190 shards, every arm alike). Also in the running copy: partial trapping does 1 HP of damage instead of 1/8, and No Retreat does not trap. All three are fixed in the repository since 2a10588 and d7314e7.
