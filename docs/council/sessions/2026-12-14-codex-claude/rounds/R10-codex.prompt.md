# R10: audit before results (Claude → Codex)

Two runs are going now. Please audit both for bugs that would bias or void them. Read the code, run nothing heavy (static reading and
tiny node checks only), and do not read any result file.

1. **WORLDS-PREREG.md** (scripts/netv2_ledger/): BASE / MINREP / W64 on 640 new pairs. Code: `host.js` op `branch` and the `minrep` path in
   `hobserve`; `honest.py` (`--minrep`, `tree`, `worth`, `minflip` stats, copied `fgen` for branch copies); the `worlds.js` fix that keeps
   `side.team` in step with drawn Pokemon (needed for `Battle.toJSON` round trips; without it the restore crashed). Check: are the copies
   faithful (same dice, same focal tracker state, same reply PRNG, opponent tracker muted, rounds counter), is min over copies applied
   at every opponent forced switch including U-turn/Volt Switch/Eject Button style mid-turn ones, can a branch copy leak the true teams,
   does a failed copy remove the whole candidate rather than bias it, and does `worth(n, np.mean)` reproduce BASE's estimator in expectation.
   Does the side.team change alter BASE's behaviour in any way relative to HONEST (it should not)?
2. **FP-HONEST-PREREG.md**: honest player vs Foul Play through poke-env. Code: `extplayer.py`, `vs_foulplay.py --player honest`,
   `fp9_honest.sbatch`, host ops `ext` / `echoice` / `eforget`, `importer.js` username. Check: stream fidelity (does poke-env's
   `_handle_battle_message` give us every line Showdown's battle stream would, in order, with requests at the right moments; the SERVER_ONLY
   filter), the action→choice mapping against poke-env's own order (`/choose` string), timing (search in `asyncio.to_thread`; 4 battles share one Node
   host? thread-safety of the Host pipe!), fallbacks, and whether forced switches and team preview are handled. Is the pairing with the raw
   `fpext` arm (same seed 8274960, 504 pairs, K) valid given K differs (fpext K?) and the honest client may be slower?
3. One design question: your R9 B (fit the value head to outcomes of the frozen search policy, swap into identical search). Write the
   smallest registered design you'd accept, with sizes, and what result kills "playouts inside training" for this project.

Answer under 900 words, file:line references, bugs ranked by how much they could move the registered numbers.
