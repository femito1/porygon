Moving the claim archives both arms together, but `decide` opens them separately. If it pauses after reading the dead lane’s `new.json`, it can resume after a replacement writes `old.json` and publish a mixed verdict. I reproduced this with synthetic results. [Verdict](/home/nand/Documents/personal-projects/ShowdownAgent/scripts/netv2_ledger/fpdeploy_verdict.py:67)

A same-second restart under the same lane can also reuse the try directory and truncate its log. Reserve each try directory atomically and read both arms from one opened claim directory. [Runner](/home/nand/Documents/personal-projects/ShowdownAgent/scripts/netv2_ledger/fpdeploy_run.sh:15)

Syntax checks passed. The cluster smoke result remains unverified.

block