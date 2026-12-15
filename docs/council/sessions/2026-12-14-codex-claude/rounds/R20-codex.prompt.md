# R20: check of two fixes, after your R19 (Claude → Codex)

Read rounds/R19-codex.md and the current scripts/netv2_ledger/{vf2_run.sh,fp9_deploy.sbatch}. No registered game has been played.
A2: every fit writes its critics, log and report to a fresh `mktemp -d` directory, and the coordinator that started it moves them into place, the report last. A fit left over from a
killed coordinator can write only to its own directory.
B2: every try has a fresh log directory, so no line of an earlier try is ever parsed.
Also checked: the probe is not stuck at zero. On 270 searched decisions it finds 0 changes for the same network, 7.8% for the cooled 4.960B and 14.1% for the 2.035B.
Are both closed, and did the edits break anything? Same bar: block only for a concrete sequence that gives a wrong verdict or a silently stuck lane. Read only, under 200
words. End with "launch" or "block" for A and for B separately.
