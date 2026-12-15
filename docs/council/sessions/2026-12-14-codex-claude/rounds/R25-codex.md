`decide` reads a dead lane’s `new.json` and pauses. Release that claim, then restart with the same lane name, host and K. Once both arms are replayed, `decide` resumes and reads the replacement `old.json`. The stamps match, so it accepts the discarded `new.json`. An in-memory fixture returned `PROMOTE` for that mixed read and `KEEP` for the completed replay. [Verdict](/home/nand/Documents/personal-projects/ShowdownAgent/scripts/netv2_ledger/fpdeploy_verdict.py:67)

Cluster smoke unverified.

block