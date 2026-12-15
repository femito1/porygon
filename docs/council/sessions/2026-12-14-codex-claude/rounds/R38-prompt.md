You are auditing, read-only, new search code for a Pokemon Showdown gen 9 random-battle bot before a counted experiment. Be adversarial and concrete. Repo: current directory.

Background: our bot (network + honest one-turn search) is 60-90 on the public bot arena pkmn.bot, 9-34 against the top bot. Read scripts/netv2_ledger/DEEP-PREREG.md, then
scripts/netv2_ledger/deep.py, mirror.js, validate_mirror.js, host.js (new op `world`, packed views), scripts/netv2_early_turn/clone.js (usernames), deep_tasks.py, deep_worker.sh,
deep_score.py. Compare with honest.py, worlds.js, importer.js, pilot_host.js (submit), fastenv/js/tracker.js.
Measured: rebuilt opposing view equals the real one field for field in 98.1% of 3,482 random-play positions when the team order is aligned. In 8-game smokes the prior-weighted mean of Q(depth) minus
the root critic drifts by about -2 points by depth 4 to 8 (no more afterwards), errors 0, void roots 0 to 11 of about 90.

Answer, most important first:
1. BUGS that would bias the result or leak the true hidden state into the search. Trace it: does anything from the real battle other than the focal player's stream reach a world? Is the opposing tracker right
   (role, names, requests, active, Tera, PP, trapped, Illusion, first request with wait:true)? Does the focal tracker stay consistent after the fork? Are rejected choices handled right in step > 0?
2. Can the -2 drift come from a bug (e.g. the opponent's simulated view holding something about OUR side it should not, HP rounding, a sampled team stronger than real ones)?
3. Why might a root be void so often (11 of 90 in one smoke)? Is dropping worlds where one candidate failed a selection bias?
4. Is the design able to answer the question (arms, sizes, the 1-point screen rule, the confirmation)? Anything that would make you not launch tonight?
5. The single most valuable change to the search itself, given what top bots do (Jaxcalibur: 20,480 rollouts, 32 worlds, 2 turns, own network on both sides; +100-150 Elo. MissingNo.Zero: 71 -> 81% vs Foul Play with a
   short search). We never search forced switches (after a faint or a pivot move): how much do you expect from that?
End with APPROVE or a list of must-fix items. Under 700 words.
