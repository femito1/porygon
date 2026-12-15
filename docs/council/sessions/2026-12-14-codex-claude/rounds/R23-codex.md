`NONE YET` stays lane-local, and the current Slurm wrapper returns the runner’s exit status. Monitoring `STATUS.<lane>` covers the two older queued jobs’ masked exits. [Runner](/home/nand/Documents/personal-projects/ShowdownAgent/scripts/netv2_ledger/fpdeploy_run.sh:48) · [Slurm wrapper](/home/nand/Documents/personal-projects/ShowdownAgent/scripts/netv2_ledger/accel.sbatch:17)

- A failed archive `mv` still publishes the new claim. The replacement then skips the surviving arm JSON and can pair it with a result from a different host or K. [Claim handling](/home/nand/Documents/personal-projects/ShowdownAgent/scripts/netv2_ledger/fpdeploy_run.sh:35)
- Even when archival succeeds, a takeover reuses the same try paths, deleting prior run output and overwriting logs needed to report every replay. [Try paths](/home/nand/Documents/personal-projects/ShowdownAgent/scripts/netv2_ledger/fpdeploy_run.sh:17) · [Preregistration](/home/nand/Documents/personal-projects/ShowdownAgent/scripts/netv2_ledger/FPDEPLOY-PREREG.md:19)

Both scripts passed `bash -n`. Cluster execution remains unverified.

block