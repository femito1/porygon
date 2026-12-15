**A2 closes the orphaned fit race, but publication can still race a restart.** Pause the checkpoint `mv` before it renames either file, then kill only the coordinator. The restart sees no report, refits, and completes the probe. Resume the orphaned `mv` before the restart copies the selected critic. If the fits produced different weights, the match uses the old critic while the probe certified the new one. The checksum is written after the copy, so it accepts the replacement. [vf2_run.sh](/home/nand/Documents/personal-projects/ShowdownAgent/scripts/netv2_ledger/vf2_run.sh:42)

**B2 is closed.** Startup checks, iteration checks, and finish parsing all use the fresh log directory. A hard-killed try’s `Winner:` lines stay outside the retry’s inputs. I found no regression in B. [fp9_deploy.sbatch](/home/nand/Documents/personal-projects/ShowdownAgent/scripts/netv2_ledger/fp9_deploy.sbatch:50)

Both scripts passed `bash -n`. Cluster execution remains unverified.

**A** block  
**B** launch