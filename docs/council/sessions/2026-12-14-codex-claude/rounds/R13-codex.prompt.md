# R13: confirm the R12 fixes (Claude → Codex)

Since R12 (last commit): `compare.py` now counts a pair only with exactly one game per seat, as `check_complete.py` does, and with one arm it gives the
arm's score; `nv_run.sh` uses it for arm scores (oracle_analyse kept as -stats). `noise_check.py` returns VOID on <80% matched, <3 rows,
or undefined r; nulls for undefined diagnostics. `honest.py` adds `partial` per game (searched decisions where some menu candidate went unscored).
The registration is qualified as you asked. Synthetic tests: duplicate seat → the pair is excluded in both compare and the checker; no overlap → VOID;
flat advantages → VOID.
Read only; tiny checks allowed; no WORLDS/Foul Play results. Under 250 words: "launch" or "block" with reasons.
