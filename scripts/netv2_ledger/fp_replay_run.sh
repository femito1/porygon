#!/usr/bin/env bash
# fp_replay_run.sh DIR one|two : one job of the replay against Foul Play (FREE-PREREG.md). Both arms, one after the other on this machine, with the same code, teams, clock rule and
# ceiling; the second job plays them in the other order on other teams. First a pilot of 24 games per arm on teams of its own, read for reliability only: not fit, no games.
# Inside an allocation of its own (1 GPU, 24 cores, 3 days). DIR holds code/, net.pt, P4.pt and REGISTRATION.sha256. An arm that fails stops the job. A job that failed for a reason
# outside the player is played again whole: move its folder aside first (runs/one -> runs/one.failed-1). `smoke` tries the script out on teams that no job uses, and is never scored.
set -uo pipefail
# nothing of the caller's settings reaches the games
[ -n "${FPR_CLEAN:-}" ] || exec env -i FPR_CLEAN=1 HOME="$HOME" USER="$USER" PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 SLURM_JOB_ID="$SLURM_JOB_ID" CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" bash "$0" "$@"
ulimit -Su hard
L=$(realpath "$1"); JOB=$2 N=504; B=/vol/bitbucket/fr1226/porygon-ws-netv2; PY=/vol/bitbucket/fr1226/gloria/.venv/bin/python
case "$JOB" in  # the registered jobs; fp_replay.py holds the same table
  one) SEED=8274960 ORDER="free mix" ;; two) SEED=8274970 ORDER="mix free" ;; smoke) SEED=8274990 ORDER="free mix" N=26 ;;
  *) echo "job: one or two" >&2; exit 2 ;;
esac
OUT=$L/runs/$JOB; STATUS=$OUT/STATUS
mkdir -p "$L/runs"; mkdir "$OUT" || { echo "$OUT exists: not played twice" >&2; exit 1; }
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$STATUS"; }
fail() { say "FAILED $*"; exit 1; }
registered() {  # registered start|end : the list made again must be the registered one (no file changed, gone or added); it is kept, and the scorer wants its committed hash in both jobs
  bash "$L/code/scripts/netv2_ledger/fp_replay_register.sh" "$L" > "$OUT/$1.sha256" && cmp "$OUT/$1.sha256" "$L/REGISTRATION.sha256" || fail "registration: files changed"
  say "files at the $1: $(sha256sum < "$OUT/$1.sha256" | cut -d' ' -f1)"
}
registered start
say "registered files as listed; $(nproc) cores, $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
TMPDIR=$(mktemp -d /tmp/fpr.XXXX) || exit 1
export HC=$L/code TMPDIR SLURM_SUBMIT_DIR=$B
cd "$B" || exit 1

play() {  # play ARM GAMES SEED FOLDER
  local min tau rc
  case "$1" in free) min=0.0 tau=0.0 ;; mix) min=0.01 tau=0.01 ;; esac
  mkdir -p "$4"; say "$4: $1, $2 games, seed $3, on $(hostname)"
  OUTROOT=$4 bash "$HC/scripts/netv2_ledger/fp9_deep.sbatch" "$L/net.pt" "$2" --gen 9 --seed "$3" --k 12 --fp-iters 200000 --temperature 0.5 --device cuda \
    --deep '{"weights": [0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125], "worlds": 64, "chunk": 64, "seconds": 30, "device": "cuda", "first": 1.0, "later": 1.0, "other": "'"$L/P4.pt"'", "min_prob": '$min', "tau": '$tau'}' > "$4.log" 2>&1
  rc=$?
  say "$4: exit $rc, $(cat "$4"/foulplay-*/battles.jsonl 2>/dev/null | wc -l) of $2 games"
  [ "$rc" = 0 ] || fail "$1: the arm is not complete, nothing more is played"
}
fit() { "$PY" "$HC/scripts/netv2_ledger/fp_replay.py" --audit "$1" "$2" >> "$STATUS" 2>&1; }  # fit FOLDER GAMES: prints faults only, no result

for arm in $ORDER; do play "$arm" 24 $((SEED + 1)) "$OUT/pilot/$arm"; done
fit "$OUT/pilot" 24 || fail "pilot: not fit, nothing played"
for arm in $ORDER; do play "$arm" "$N" "$SEED" "$OUT/$arm"; done
registered end
fit "$OUT" "$N" || fail "not fit to be scored"
say "COMPLETE"
