# Search checkpoint comparison, 2026-12-07

The 3.920-billion-decision cooled checkpoint won the earlier raw comparison
against the current 2.035-billion-decision incumbent. This new test keeps
the incumbent's search settings and swaps the checkpoint on one side.
It addresses whether to advance the candidate to independent validation.

The two-pair engineering smoke is running in data-host step1566900.36 on
parrot. Launcher PID252232. The step uses the host's A16, two search
expansion workers per player and two concurrent games. The launcher hashes
the pinned inputs, audits both smoke pairs, and starts the registered 300
pairs if the smoke passes. Matches use the historical duplicate server and
the same frozen candidate and incumbent across all blocks. An 11-hour total
cap fits within the current host allocation. The benchmark slot remains
reserved for the Tera and fixed-budget Foul Play jobs.

Canonical directory:
`/vol/bitbucket/fr1226/porygon-ws-fastenv/council/cd3915-search-20261207`.
Read `STATUS`, `FAILED`, `smoke-audit.json`, `primary-audit.json` and
`VERDICT.txt`. Both checkpoints and the build were checked under the
manifest before the smoke. The audit tests and Lookahead2 suite passed,
15 tests total. [Protocol](CD3915-SEARCH-PREREG.md) ·
[Launch manifest and driver](evidence/cd3915-search-launch-20261207.json).

The two council reviewers weighed this direct deployment-relevant comparison
against a fast raw common-opponent panel. The latter can use the separately
trained parked P4 policy as a follow-up. Its main contrast should compare
cd3915 and cd2030 against the same P4 model and team pairs. P4 shares training
components with G9q, so this panel would establish transfer across a second
lineage. External validation still needs strong independent opponents.
The legal-information search work has a separate engineering path through
semantic action alignment and hidden-state invariance tests.

At 17:00:49 UTC the run entered PRIMARY. The smoke finished four games in
142 seconds with 142 candidate and 145 incumbent searches. A separate
audit of the finished records matched the cluster smoke audit exactly.
The four smoke scores are excluded from the registered comparison.

## Primary result

The trial finished at 23:37 UTC on 2026-12-07. The candidate scored
**51.00% over 300 paired teams and 600 games**, with a paired 95% interval
of **47.21% to 54.79%**. The registered decision was **UNRESOLVED**.
Keep the incumbent as the deployment reference. The comparison leaves
room for small gains or losses under this search recipe.

A local rerun of the frozen auditor matched the cluster audit byte for
byte across all six blocks. The input manifest and launcher matched their
launch records. Total gameplay took 23,694 seconds. The audit includes
21,838 candidate and 21,926 incumbent searches. [Primary audit and raw record hashes](evidence/cd3915-search-primary-20261207.json)
