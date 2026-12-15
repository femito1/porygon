Fourth audit, read-only, concise. Your three R29 points (docs/council/sessions/2026-12-14-codex-claude/rounds/R29-codex.md) are fixed:
1. scripts/bench_psbot_match.py wraps poke-env's Player.choose_random_singles_move, which both choose_random_move and the strict=False conversion fallback call. 2. pool.py flags only fully identical log lines, so a retry of a request is allowed.
3. run-after-fpdeploy.sh publishes VERDICT.json, FINISHED and STATUS before archiving, and archive logging is best effort.
The earlier rehearsal (three 2-pair matches, excluded seed, full budget, real cluster files) was valid: 474 of 474 searches in time, slowest 1.9 s, no random moves.
Check these three fixes in the working tree (git diff; scripts/netv2_resume_20261214/psbot/). List only must-fix problems that can realistically happen in this launch. Last line APPROVE or DO NOT LAUNCH.
