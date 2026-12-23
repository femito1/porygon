#!/bin/bash
#SBATCH --job-name=ws-matches
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --exclude=dove04
#SBATCH --output=/vol/bitbucket/fr1226/porygon-ws-netv2/council/diversity-20261220/match-%j.out
# match.sbatch WORKERS SIGHT_WORKERS BLOCK... : the matches of PREREG.md for these blocks, each as soon as its three runs are trained (no score is computed here). With SIGHT_WORKERS > 0
# then the matches of SIGHT with the search (netv2_sight/SEARCH-PREREG.md) until all 2,250 shards are there. A machine frees only its own claims, so the ones left by dove04, whose job
# ends 2026-12-24 10:08Z, are freed here after that.
ulimit -Su hard
C=/vol/bitbucket/fr1226/porygon-ws-netv2/council; D=$C/diversity-20261220; S=$C/sightsearch-20261223; W=$1 SW=$2; shift 2
echo "$(date -u +%FT%TZ) $(hostname) cpus=$SLURM_CPUS_ON_NODE blocks $*"
for b in "$@"; do
  until [ "$(ls "$D/runs/b0$b"-{O,H,S}/DONE 2>/dev/null | wc -l)" = 3 ]; do sleep 120; done
  for try in 1 2 3; do bash "$D/play.sh" "$b" "$b" "$W" && break; sleep 60; done
done
[ "$SW" -gt 0 ] || exit 0
while [ "$(ls "$S"/{sight,blind,live}/done | grep -c '^sightsearch-')" -lt 2250 ]; do
  if [ "$(date -u +%Y%m%d%H%M)" -gt 202612241020 ]; then
    for c in "$S"/{sight,blind,live}/claims/sightsearch-*; do
      [ ! -d "$c" ] || [ -e "${c%/claims/*}/done/${c##*/}.jsonl.gz" ] || ! grep -q '^dove04' "$c/who" 2>/dev/null || rm -r "${c:?}"
    done
  fi
  bash "$S/new/search_run.sh" run "$SW"; sleep 600
done
