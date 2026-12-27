#!/usr/bin/env bash
# look1.sh 0|1 : look 1 of PREREG.md, played and decided without a person. One copy in each arm's job (0 = small's, 1 = big's), started early: it waits for both halves, plays its half of the shards on the
# card that its runner leaves idle (await GO2), and copy 0 scores once and applies the rule: GO2 (the training goes on) or STOP (upper end below -1: STAY SMALL FOR NOW). A = big, B = small, win rate of A.
# The match code, its settings and the scoring are those of netv2_sight/eval.sh. Games are written to this machine first: the shared disk may be full. LOOK_* are for the test with early networks.
set -uo pipefail; ulimit -Su hard
W=/vol/bitbucket/fr1226/porygon-ws-netv2; D=$W/council/size-20261224; O=${LOOK_DIR:-$D/look1}; H=$W/council/p1-tera/h2h; G=/vol/bitbucket/fr1226/gloria; PY=$G/.venv/bin/python
ME=$1 SEED=${LOOK_SEED:-9122801} NSH=${LOOK_NSH:-100} SP=${LOOK_SP:-400} PAR=2 WORKERS=4; STAGE=${LOOK_STAGE:-half}; A=$D/big/$STAGE/final.pt B=$D/small/$STAGE/final.pt
L=$(mktemp -d /tmp/ws-size-look1.XXXXXX); trap 'rm -rf "$L"' EXIT; trap 'exit 143' TERM INT
END=$(( ${SLURM_JOB_END_TIME:?} - 1800 )); mkdir -p "$O/shards"; exec 9> "$O/lock-$ME"; flock -n 9 || { echo "already waits"; exit 1; }
say() { echo "$(date -u +%FT%TZ) look1 $ME: $*" | tee -a "$O/STATUS"; }
die() { say "STOPPED: $*"; exit 1; }
surely() { until "$@"; do [ "$(date -u +%s)" -lt $END ] || die "no time left: $*"; sleep 60; done; }
have() { find "$O/shards" -name 'shard-[0-9][0-9][0-9][0-9].jsonl' | wc -l; }
both() { [ -e "$A" ] && [ -e "$B" ]; }
[ "$(md5sum < "$H/spd_h2h_tera.py" | cut -c1-8)" = 669386f3 ] && [ "$(md5sum < "$H/spd_host.js" | cut -c1-8)" = d1b10ac2 ] || die "the match code is not the pinned one"
say "waits for both networks on $(hostname -s)"; surely both; sleep 5; cp "$A" "$L/a.pt" && cp "$B" "$L/b.pt" && cmp "$A" "$L/a.pt" && cmp "$B" "$L/b.pt" || die "networks"
nets="$(sha256sum < "$L/a.pt" | cut -c1-16) $(sha256sum < "$L/b.pt" | cut -c1-16) $SEED $NSH $SP"
put_nets() { echo "$nets" > "$O/NETS-$ME"; }; surely put_nets
export H2H_DIR=$H SPD_FASTENV_JS=$W/tree-2e03cc6/fastenv/js PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11 PORYGON_NODE=$G/.node/bin/node OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
out() { cp "$1" "$O/shards/.$2.$ME.tmp" && cmp -s "$1" "$O/shards/.$2.$ME.tmp" && mv "$O/shards/.$2.$ME.tmp" "$O/shards/$2"; }
one() {
  local n; n=shard-$(printf %04d "$1").jsonl; [ ! -f "$O/shards/$n" ] || return 0
  "$PY" "$H/spd_h2h_tera.py" run --a "v2:$L/a.pt,temperature=0.5" --b "v2:$L/b.pt,temperature=0.5" --pairs "$SP" --shard "$1" --seed "$SEED" --out "$L/shards" --format gen9randombattle \
    --workers "$WORKERS" --v2-src "$W/tree-2e03cc6/src" --device cuda --progress 0 --overwrite > "$L/shard-$1.log" 2>&1 || { tail -n 3 "$L/shard-$1.log" | grep -v "win rate" > "$O/failed-$1.txt"; return 1; }
  [ "$(wc -l < "$L/shards/$n")" = "$SP" ] && surely out "$L/shards/$n" "$n"
}
mkdir -p "$L/shards"; say "plays its half of $NSH x $SP pairs"
for try in 1 2 3; do for ((j = ME; j < NSH; j += 2)); do while [ "$(jobs -rp | wc -l)" -ge $PAR ]; do wait -n || true; done; one "$j" & done; wait; done
say "its half is played, $(have) of $NSH there"
[ "$ME" = 0 ] || exit 0
last=$(have); since=$(date +%s)  # the other half: waited for as long as it grows; after 40 minutes without a new shard this copy plays the rest
while [ "$(have)" -lt "$NSH" ]; do
  sleep 20; now=$(have); [ "$now" = "$last" ] || { last=$now; since=$(date +%s); }
  [ $(( $(date +%s) - since )) -lt ${LOOK_WAIT:-2400} ] || { say "nothing new from the other half: plays the rest itself"; for try in 1 2 3; do for ((j = 1; j < NSH; j += 2)); do while [ "$(jobs -rp | wc -l)" -ge $PAR ]; do wait -n || true; done; one "$j" & done; wait; done; [ "$(have)" = "$NSH" ] || die "only $(have) shards"; }
done
[ ! -e "$O/NETS-1" ] || [ "$(cat "$O/NETS-1")" = "$nets" ] || die "the two machines played other networks"
[ ! -e "$O/RESULT.txt" ] || die "scored before"
"$PY" -I - "$O/shards" $((NSH * SP)) > "$L/result" <<'P' || die "scoring failed: $(tail -n 1 "$L/result")"
import glob, json, math, sys
r = [json.loads(l) for f in sorted(glob.glob(sys.argv[1] + "/shard-*.jsonl")) for l in open(f)]
n = int(sys.argv[2]); assert len(r) == n and {x["pair"] for x in r} == set(range(n)), "pairs missing or double"
v = sum(g["void"] for x in r for g in x["games"])
if v > 0.01 * 2 * n: print(f"VOID {v} of {2 * n} games: replay on new seeds"); sys.exit(0)
s = [x["score"] for x in r]; m = sum(s) / n; h = 1.96 * math.sqrt(sum((x - m) ** 2 for x in s) / (n - 1) / n)
print(f"big against small {100 * m:.2f} [{100 * (m - h):.2f}, {100 * (m + h):.2f}] {n} pairs, {v} void games")
print("STOP" if 100 * (m + h) < 49 else "GO2")
P
keep() { cp "$L/result" "$O/RESULT.txt" && cmp -s "$L/result" "$O/RESULT.txt"; }; surely keep
d=$(tail -n 1 "$O/RESULT.txt"); case $d in STOP|GO2) surely touch "${LOOK_DIR:-$D}/$d"; say "scored once: $d";; *) say "no decision: $d";; esac
