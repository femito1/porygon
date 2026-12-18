#!/usr/bin/env bash
# fp_replay_run.sh DIR NAME SEED FIRST SECOND : one job of the replay against Foul Play (FREE-PREREG.md). Both arms, one after the other on this machine, with the same code, teams, clock
# rule and ceiling; the second job plays them in the other order on other teams. First a pilot of 24 games per arm on teams of its own, read for reliability only: not fit, no games.
# Inside an allocation of its own (1 GPU, 24 cores). DIR holds code/, net.pt, P4.pt and REGISTRATION.sha256.
set -uo pipefail
ulimit -Su hard
L=$(realpath "$1"); JOB=$2 SEED=$3 FIRST=$4 SECOND=$5 N=${N:-504}; B=/vol/bitbucket/fr1226/porygon-ws-netv2; PY=/vol/bitbucket/fr1226/gloria/.venv/bin/python
[ "$FIRST $SECOND" = "free mix" ] || [ "$FIRST $SECOND" = "mix free" ] || { echo "arms: free mix, or mix free" >&2; exit 2; }
[[ "$SEED" =~ ^[0-9]+$ ]] || { echo "SEED: a number" >&2; exit 2; }
OUT=$L/runs/$JOB; STATUS=$OUT/STATUS
[ -e "$OUT" ] && { echo "$OUT exists: not played twice" >&2; exit 1; }
mkdir -p "$OUT"; say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$STATUS"; }
(cd "$L" && sha256sum --check --quiet REGISTRATION.sha256) || { say "FAILED registration"; exit 1; }
TMPDIR=$(mktemp -d /tmp/fpr.XXXX) || exit 1
export HC=$L/code TMPDIR SLURM_SUBMIT_DIR=$B
cd "$B" || exit 1

play() {  # play ARM GAMES SEED FOLDER
  local min tau
  case "$1" in free) min=0.0 tau=0.0 ;; mix) min=0.01 tau=0.01 ;; esac
  mkdir -p "$4"; say "$4: $1, $2 games, seed $3, on $(hostname)"
  OUTROOT=$4 bash "$HC/scripts/netv2_ledger/fp9_deep.sbatch" "$L/net.pt" "$2" --gen 9 --seed "$3" --k 12 --fp-iters 200000 --temperature 0.5 --device cuda \
    --deep '{"weights": [0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125], "worlds": 64, "chunk": 64, "seconds": 30, "device": "cuda", "first": 1.0, "later": 1.0, "other": "'"$L/P4.pt"'", "min_prob": '$min', "tau": '$tau'}' > "$4.log" 2>&1
  say "$4: exit $?, $(cat "$4"/foulplay-*/battles.jsonl 2>/dev/null | wc -l) of $2 games"
}

for arm in "$FIRST" "$SECOND"; do play "$arm" 24 $((SEED + 1)) "$OUT/pilot/$arm"; done
(cd "$HC/scripts/netv2_ledger" && "$PY" -c 'import sys; from fp_replay import audit; bad = audit(sys.argv[1])[1]; print(bad); sys.exit(any(bad.values()))' "$OUT/pilot") >> "$STATUS" 2>&1 \
  || { say "FAILED pilot: not fit, nothing played"; exit 1; }
for arm in "$FIRST" "$SECOND"; do play "$arm" "$N" "$SEED" "$OUT/$arm"; done
say "ENDED: fp_replay.py decides whether it is fit"
