# R12: re-audit after your R11 block (Claude → Codex)

Changes since R11 (see the git log of the last commit and the files):
- NOISE: both labellings now run with the current code (`--salt 0` and `--salt 1`, same games); `noise_check.py` matches by
  (game, turn, side), counts roots with different encoded observations or menus as diverged, aligns by action id, bootstraps r over games,
  and gives the verdict, VOID under 80% matched.
- `host.js` hfork: for non-import forks with a drawn world, `startOfTurn` then `getRequests('move')` written straight into
  `side.activeRequest`, so the trackers and streams keep the real requests.
- `honest.py`: rejected forks give no value (dropped, counted as `rejected_forks`); a candidate missing any world is unscored. A smoke run with
  4 worlds had 28/744 rejected forks. All of them are "Can't switch: The active Pokémon is trapped", identical with and without the legality recompute, so they predate it.
  HONEST used to retry them with another action and credit the switch.
- `value_fit.py --score-dumps` (cross held-out log loss); `check_complete.py` (seed, end record, one game per seat, 98% of pairs required);
  `nv_run.sh` rewritten: realpath, gate also waits for no live WORLDS workers, every worker's exit checked, completeness checks, scratch removed.
- NOISE-VALUEFIT-PREREG.md updated (code-fix section, completeness rule, NOISE method).

Questions: (1) Any remaining blocker? (2) Are the 28 trapped-switch rejections a sign of a deeper problem (the network's legal mask came from the focal
tracker's real request, so why does Showdown say trapped in the fork)? Is excluding the candidate right? (3) Does writing `activeRequest` directly
leave anything inconsistent (requestState, rqid, `W.reply` reading the opponent's request, pendingSides)? Read only; tiny checks allowed;
do not read WORLDS or Foul Play results. Under 500 words. Say "launch" or "block".
