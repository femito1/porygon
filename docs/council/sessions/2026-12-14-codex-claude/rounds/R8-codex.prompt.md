Round 8: audit. Read scripts/netv2_ledger/{importer.js,IMPORT-PREREG.md,validate_import.js,worlds.js,host.js} and the honest.py --import path.
The importer rebuilds a Showdown battle from ONE player's stream so honest search can run against outside opponents (Foul Play, the ladder).
Validation on 919 random-play roots: 856 exact on all compared fields. The import match (same seeds as HONEST) is running; do not wait for it.
Read only. Short CPU-only node or python runs are allowed if they need no network or cluster (e.g. `node scripts/netv2_ledger/validate_import.js 20 5`). About 30 commands.

1. LEAKS: does anything in the import path read information the focal player could not have (the true battle, the other stream, true teams, the
   opponent's request)? Check host.js isave/hfork, importer.js, worlds.js, and what the focal tracker is fed. file:line.
2. FIDELITY: what does validate_import.js NOT compare that matters for one-turn outcomes (e.g. items consumed, abilities changed, forme changes, Illusion,
   Transform, Substitute HP, Future Sight/Wish slot conditions, Stellar tera, Commander, Protosynthesis from Booster Energy, Toxic counters across switches,
   sleep counter reset, faintedLastTurn for Retaliate/Last Respects, timesAttacked for Rage Fist, side.totalFainted, hazards' setter)? Rank by expected
   frequency × impact in gen9 random battles with a policy (not random) player. Propose the 5 highest-value fixes with code-level detail.
3. RANDOM-PLAY BIAS: the validation uses random self-play. What failure modes would a strong policy hit more often (e.g. more setup, more switching,
   more status) and how would you change the validator to cover them cheaply?
4. PREDICT the import match score and the paired difference from HONEST (63.44).
At most 1,200 words, plain English, final message.
