#!/usr/bin/env bash
# challenger.sh keep | cool | rehearse : the challenger of PREREG.md. keep: waits for the main training's first saved state at or above 7,085.69M decisions and copies it (its home folder holds only the two newest).
# cool: 5M decisions as SIGHT's cooldown (netv2_sight/run_sight.sh, cool), on a T4 (smaller micro-batches and cache: the same updates); the main training is only read. Leaves challenger/net.pt, its lists and its registration.
# rehearse: the same way from the newest state now, a few updates, in a folder of its own. May be started again: goes on from its newest state.
set -uo pipefail; ulimit -Su hard
S=/homes/fr1226/porygon-runs M=${M7_DIR:-/homes/fr1226/porygon-runs/main7085} B=/vol/bitbucket/fr1226/porygon-ws-netv2 PY=/vol/bitbucket/fr1226/gloria/.venv/bin/python; ME=$1 AT=${M7_AT:-7085690000} CD=5000000
[ "$ME" = rehearse ] && D=$M/rehearsal || D=$M/challenger; mkdir -p "$D"; exec 9> "$D/lock-$([ "$ME" = keep ] && echo keep || echo cool)"; flock -n 9 || { echo "already runs"; exit 1; }
say() { echo "$(date -u +%FT%TZ) $ME ($(hostname -s)): $*" | tee -a "$D/STATUS"; }
die() { say "STOPPED: $*"; exit 1; }
steps_of() { "$PY" -c "import sys, torch; print(torch.load(sys.argv[1], map_location='cpu', mmap=True, weights_only=False)['counters']['steps'])" "$1" 2>/dev/null || echo 0; }
copy() { cp -p "$1" "$2.tmp" && cmp -s "$1" "$2.tmp" && mv "$2.tmp" "$2" || { rm -f "$2.tmp"; return 1; }; }
if [ "$ME" = keep ]; then
  while [ ! -e "$D/base.pt" ]; do for f in "$S"/sighted/ckpt/ckpt_*.pt "$B"/runs/r1/*/G9q/checkpoints/ckpt_0[78]*.pt; do n=$(basename "$f" .pt); n=${n#ckpt_}
      case $n in *[!0-9]*|"") continue;; esac; n=$((10#$n))  # no file yet: the pattern itself, and bash leaves the whole block at such a number (it fell through to the cooldown's wait until 2026-12-30)
      [ -f "$f" ] && [ "$n" -ge "$AT" ] && [ $((n - AT)) -lt 10000000 ] && [ "$(steps_of "$f")" = "$n" ] && copy "$f" "$D/base.pt" && say "kept $f: $n decisions, $(sha256sum "$D/base.pt" | cut -c1-16)" && break; done
    [ -e "$D/base.pt" ] || sleep "${M7_AGAIN:-120}"; done; exit 0
fi
[ "$ME" = cool ] || [ "$ME" = rehearse ] || die "keep came past its end"
[ "$ME" != rehearse ] || { CD=${M7_FEW:-170000}; [ -e "$D/base.pt" ] || copy "$(ls "$S"/sighted/ckpt/ckpt_*.pt | tail -n 1)" "$D/base.pt" || die "no state"; }
until [ -e "$D/base.pt" ]; do sleep 60; done
from=$(steps_of "$D/base.pt"); [ "$from" -gt 0 ] || die "base.pt cannot be read"
near=/tmp/main7085-${SLURM_JOB_ID:?}-$ME; trap 'rm -rf "$near"' EXIT
. $B/pkmnbot/common.sh; export PYTHONPATH=$S/sighted/src OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
opponents() {  # links to the opponents that the main training had at this state, whatever disk has them: every file whole, no gap since the first sighted one (6,787.5M; the training itself has none between 6,780.0M and that)
  local d f n; rm -rf "$near/pool"; mkdir -p "$near/pool/frozen" || return 1
  d=$(ls -d "$B"/runs/r1/*-1604209/G9q/pool | tail -n 1); for f in "$d"/frozen/*.pt; do ln -s "$f" "$near/pool/frozen/"; done
  for f in "$d"/[0-9]*.pt "$S"/sighted/pool/[0-9]*.pt; do n=$(basename "$f" .pt); [ $((10#$n)) -gt "$from" ] || [ -e "$near/pool/$n.pt" ] || [ "$(stat -c %s "$f")" -lt 12000000 ] || ln -sf "$f" "$near/pool/$n.pt"; done
  head -qc 1 "$near"/pool/*.pt "$near"/pool/frozen/*.pt | wc -c > "$near/read"
  ls "$near/pool" | grep pt | awk -F. -v from="$from" '{n = $1 + 0; if (n > 6788000000 && n - last > 3200000) bad = 1; last = n; k++} END {exit bad || k < 2418 || from - last > 3200000}' &&
    [ "$(cat "$near/read")" = "$(find "$near/pool" -name '*.pt' | wc -l)" ]; }
until opponents; do say "opponents missing or with a gap, again in 5 minutes"; sleep 300; done
say "cools base.pt ($from) for $CD decisions against $(ls "$near/pool" | grep -c pt) + $(ls "$near/pool/frozen" | wc -l) opponents, $(sha256sum "$D/base.pt" | cut -c1-16)"
total=$((from + CD)); mkdir -p "$near/run/checkpoints" "$D/run"
for try in 1 2 3 4; do [ ! -e "$D/net.pt" ] || break
  best=$D/base.pt; f=$(ls "$D"/run/ckpt_*.pt 2>/dev/null | tail -n 1); [ -z "$f" ] || [ "$(steps_of "$f")" -le "$from" ] || best=$f
  (while sleep 120; do f=$(ls "$near"/run/checkpoints/ckpt_*.pt 2>/dev/null | tail -n 1); [ -z "$f" ] || [ -e "$D/run/$(basename "$f")" ] || copy "$f" "$D/run/$(basename "$f")"; cp "$near/run/train.log" "$D/run/" 2>/dev/null; ls "$D"/run/ckpt_*.pt 2>/dev/null | head -n -1 | xargs -r rm -f; done) > /dev/null 2>&1 9>&- & keeper=$!
  "$PY" -u -m porygon.v2.train --format gen9randombattle --collector fastenv --fastenv-workers 8 --fastenv-battles 48 --n-battles 16 --pool-battles 16 --ports 24448-24448 \
    --rollout 40960 --batch-size 4096 --micro-batch 1024 --n-epochs 3 --lr 7e-05 --warmup-steps 1000000 --clip-range 0.1 --gamma 0.9999 --gae-lambda 0.754 \
    --ent-coef 0.01 --zero-avoid-coef 0.003 --vf-coef 0.5 --aux-coef 0.1 --max-grad-norm 0.5 --weight-decay 0.01 --ema-decay 0.999 --no-bf16 --no-overlap \
    --kl-anchor $B/runs/pretrain/P3-g9-s2.pt --kl-anchor-coef 0.1 --kl-anchor-decay-steps 50000000 --critic-warmup-steps 1000000 \
    --frozen $B/runs/pretrain/P3-g9-s2.pt --p-frozen 0.67 --frozen-best --p-baseline 0.08 --anchor $B/runs/pretrain/P1-g9h-dmg-s2.pt \
    --guard-entropy-rel 1.5 --guard-ptop-max 0.6 --guard-anchor-drop 0.15 --pool-alarm-updates 5 \
    --stacked-opp --snapshot-cache 96 --snapshot-cache-cpu 0 --snapshot-every 2500000 --checkpoint-every 1250000 --stall-seconds 900 --eval-every 1000000000000 --grad-ratio-every 0 \
    --own-tera-visible --resume "$best" --total-steps "$total" --cooldown-start "$from" --final-lr-frac 0.1 --guard-entropy-min 0.35 --run-dir "$near/run" --pool-dir "$near/pool" >> "$D/run/stdout.log" 2>&1 9>&-
  rc=$?; kill $keeper; wait $keeper 2>/dev/null; cp "$near/run/train.log" "$D/run/"; [ ! -e "$near/run/GUARD_TRIPPED" ] || die "guard: $(head -c 300 "$near/run/GUARD_TRIPPED")"
  got=$(steps_of "$near/run/final_model.pt"); say "trainer ended with $rc at $got"
  [ "$got" -ge "$total" ] && copy "$near/run/final_model.pt" "$D/net.pt" && say "cooled: $got decisions, $(sha256sum "$D/net.pt" | cut -c1-16)"
done
[ -e "$D/net.pt" ] || die "not cooled in 4 tries"
[ "$ME" != rehearse ] || { touch "$D/PASSED"; exit 0; }
if [ ! -e "$D/REGISTRATION.sha256" ]; then ln -sfn ../code "$D/code"; mkdir -p "$D"/{claims,parts,done}; cp "$M"/sight/tasks-{front,back}.txt "$D/" || die "lists"
  (cd "$D" && { find -L code -type f ! -path '*/__pycache__/*' | sort; echo net.pt; ls ../*.pt tasks-*.txt; } | xargs -d '\n' sha256sum > REG.tmp && mv REG.tmp REGISTRATION.sha256) || die "registration"
  [ "$(grep -v ' net.pt$' "$D/REGISTRATION.sha256")" = "$(grep -v ' net.pt$' "$M/sight/REGISTRATION.sha256")" ] || die "not the program, the opponents or the lists of the incumbent"; say "registered"
fi
