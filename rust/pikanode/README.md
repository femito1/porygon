# pikanode: search positions in a fast simulator

[pikapro](https://github.com/spedr/pikapro-engine) (MIT, Rust) plays Gen 9 random battles like Pokemon Showdown, random number for random number. This folder lets our search use it.

- `patch.py SRC` adds `Battle::resume` (start from a given position) and `Resumed` (its message stream) to pikapro at commit `bd86e07`.
- `src/lib.rs`: a Node addon with `load`, `fork`, `choose`, `request`, `status`. `position.js` writes a Showdown battle as the JSON that `load` reads; it throws on what it cannot represent.
- `pika.js`: a battle that looks like our `TrackedBattle`, used by `scripts/netv2_ledger/host.js` when `deep.py` runs with `--fast`.
- `validate.js`: plays the same random choices in both simulators, from sampled worlds or (`TRUE=1`) true battles, and compares messages, requests, network inputs and the winner at every step.
- `compare.sh`: the same searched games with both simulators must give the same numbers.

Cluster copy: `/vol/bitbucket/fr1226/pikapro` (`src`, toolchain, `build.sh`); `sync.sh` copies, builds and validates. It overwrites the binary that running jobs load: not while any job uses it. Newer builds are in `/vol/bitbucket/fr1226/pikapro-formes`.

Measured 2026-12-18, the version of that morning (8 runs of 40 or 60 games, seeds 911-916, 941, 942; six of them only with teams that hold Minior, Cramorant, Morpeko, Palafin, Eiscue, Mimikyu, Terapagos or Regigigas):
- 1,715 sampled worlds, the kind the search uses: 1,714 identical to the end, 1 played in Showdown instead.
- 1,438 true battles: 1,419 identical, 19 played in Showdown (locked move 10, Transform 4, Truant 3, Illusion 1, a type 1). None differs.
- Hints are not compared: Showdown prints some once per battle, and a loaded position does not know which were printed. Our trackers ignore them.

Showdown about 2,300 us per choice with both trackers, pikapro 410 us, on a busy machine (2026-12-15, quiet: 715 and 125).

Measured again 2026-12-18 17:50Z, after the loader also took locked moves (Outrage), charging moves and the count of fainted Pokemon: 2,752 games in both simulators (1,045 any, 648 with screens, 1,059 with faints), all identical;
19 more were played in Showdown (a changed type, Transform). See `docs/council/sessions/2026-12-16-deep/audits/R67-fpfree2.md`.

Until 2026-12-18 the loader refused every position with Minior, Cramorant or an active Slow Start (9% of sampled worlds), which made those playouts about six times slower,
and a Terastallized Ogerpon or Terapagos differed in one line when it fainted. Codex's audit of the first version found the missing state (Trace, the last move's result), now included.
