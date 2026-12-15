# pikanode: search positions in a fast simulator

[pikapro](https://github.com/spedr/pikapro-engine) (MIT, Rust) plays Gen 9 random battles like Pokemon Showdown, random number for random number. This folder lets our search use it.

- `patch.py SRC` adds `Battle::resume` (start from a given position) and `Resumed` (its message stream) to pikapro at commit `bd86e07`.
- `src/lib.rs`: a Node addon with `load`, `fork`, `choose`, `request`, `status`. `position.js` writes a Showdown battle as the JSON that `load` reads; it throws on what it cannot represent.
- `pika.js`: a battle that looks like our `TrackedBattle`, used by `scripts/netv2_ledger/host.js` when `deep.py` runs with `--fast`.
- `validate.js`: loads sampled worlds, plays the same random choices in both simulators and compares every line and request until the end.
- `compare.sh`: the same searched games with both simulators must give the same numbers.

Cluster copy: `/vol/bitbucket/fr1226/pikapro` (`src`, toolchain, `build.sh`); `sync.sh` copies, builds and validates.

Measured 2026-12-15: 548 of 555 sampled worlds identical to the end (the others are refused or Minior, refused since); 73 of 73 searched positions with the same numbers.
Showdown 619 us per choice, pikapro 38 us.
