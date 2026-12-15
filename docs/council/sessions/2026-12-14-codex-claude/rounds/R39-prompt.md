Read-only audit, round 2. You held the launch of DEEP (scripts/netv2_ledger/DEEP-PREREG.md). Fixes made since:
1. deep.py counts a position only when the turn number has advanced beyond the fork's last counted turn (a refused choice no longer adds a turn).
2. A refused root action is no longer thrown away: the network chooses again from the corrected request and the candidate keeps that result.
3. host.js op world refuses when our own active has Illusion (alive); worlds.js resample refuses for a seen, living Illusion user and skips a fainted one (new flag; off for honest.py).
4. Failures are counted by stage and reason (`why`) into the end record. deep_score.py checks distinct seats, the registered arm settings, and needs 98% of pairs complete in EVERY arm; arms are ranked on common pairs.
5. New arm D4R: also searches the replacement after a faint. importer.js rebuilds a battle paused at that choice (validated: 1,157 of 1,221 roots exact in validate_import.js with FAINT=1). Pivot moves stay raw.
6. New validate_world.js: 949 roots, 932 worlds; restored worlds equal the saved ones in both views and in full state; 927 played to the end by random play; 4 failed to deserialise, 1 repeated rejection, 1 locked move.
Smoke (excluded seeds, about 45 games): prior-weighted drift to depth 4 about -0.8 points.
Check the diffs yourself (git diff, and the new files). Is any must-fix item still open? Anything new that is wrong, above all in importer.js's faint branch, in the turn counting for D4R (root turn N, the first counted position is turn N+1) and in deep_score.py/deep_worker.sh?
End with APPROVE, or with must-fix items only. Under 350 words.
