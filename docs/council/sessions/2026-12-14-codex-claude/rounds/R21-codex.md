R20 is closed. Once a fit directory is published, an orphaned `mv -T` cannot replace it. If the orphan publishes after the restart has begun refitting, the restart’s rename fails and records `FAILED` before reaching the probe. [vf2_run.sh](/home/nand/Documents/personal-projects/ShowdownAgent/scripts/netv2_ledger/vf2_run.sh:42)

I found no caller broken by the edit. The report and critic paths still resolve, and the logs now live at `fit-S/fit.log` and `fit-R/fit.log`. `bash -n` passed. Cluster execution remains unverified.

launch