#!/bin/bash
# K1 incumbent audit r6 (one copy of each record id). Overlap on data host. Never A30.
set -uo pipefail
if [ -z "${K1_FROZEN:-}" ]; then
  cp "$0" "/tmp/k1-audit-$$.sh"
  export K1_FROZEN=1
  exec bash "/tmp/k1-audit-$$.sh"
fi
C=/vol/bitbucket/fr1226/porygon-ws-netv2
F=/vol/bitbucket/fr1226/porygon-ws-fastenv
G=/vol/bitbucket/fr1226/gloria
D=/vol/bitbucket/fr1226/porygon-ws-data
OUT=$C/runs/k1-incumbent-r6
PY=$G/.venv/bin/python
SRC=$C/scripts/netv2_k1
PRE_MD5=7a63c4dd68c1200d370d9bde9ae0643e
DECIDE_MD5=84934a00816ac594b7ac45bdb2fd444c
AUDIT_MD5=01ec119219ec1ec94306f28ce56089aa
CKPT=$C/runs/g9q-cd2030/final/02035041391.pt
CKPT_MD5=55940b3f79245514c8444bf57972487c
RECS="$D/datasets/searchlabels/records/gen9randombattle/part-0000[67].jsonl.gz"
SEED=8281206
export PORYGON_GEN=9
export PORYGON_PS=/vol/bitbucket/fr1226/porygon-ws-fastenv/ps-2026-11
export NETV2_SRC=$C/src-24c633f
export K1_FASTENV_SCRIPTS=$F/scripts/fastenv
export PYTHONPATH=$G/.engine-gen9:$F/src${PYTHONPATH:+:$PYTHONPATH}
export PATH=$G/.node/bin:$PATH
export OMP_NUM_THREADS=1
ulimit -u 4096 2>/dev/null || true
mkdir -p "$OUT"
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/STATUS"; }
md() { md5sum < "$1" | cut -c1-32; }
fail() {
  say "FAILED: $*"
  if [ ! -s "$OUT/VERDICT.txt" ]; then printf 'DECISION: FAILED\n%s\n' "$*" > "$OUT/VERDICT.txt"; fi
  exit 1
}
trap 'if [ ! -s "$OUT/VERDICT.txt" ]; then printf "DECISION: FAILED\nstep killed before a verdict\n" > "$OUT/VERDICT.txt"; fi' TERM
say "start on $(hostname -s) job ${SLURM_JOB_ID:-?} step ${SLURM_STEP_ID:-?}; nproc $(ulimit -u)"
say "gpu $(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || echo none)"
if [ -s "$OUT/VERDICT.txt" ] || [ -s "$OUT/metrics.json" ]; then
  say "result already present"
  exit 0
fi
rm -f "$OUT/SMOKE-FAILED"
[ "$(md "$SRC/K1-INCUMBENT-PREREG.md")" = "$PRE_MD5" ] || fail "pre-registration md5"
[ "$(md "$SRC/decide.py")" = "$DECIDE_MD5" ] || fail "decide.py md5"
[ "$(md "$SRC/k1_audit.py")" = "$AUDIT_MD5" ] || fail "k1_audit.py md5"
[ "$(md "$CKPT")" = "$CKPT_MD5" ] || fail "cd@2030 md5"
mkdir -p "$OUT/code" "$OUT/smoke"
chmod u+w "$OUT/PREREG.md" "$OUT/code/"*.py 2>/dev/null || true
cp "$SRC/K1-INCUMBENT-PREREG.md" "$OUT/PREREG.md"
cp "$SRC/decide.py" "$SRC/k1_audit.py" "$OUT/code/"
chmod a-w "$OUT/PREREG.md" "$OUT/code/"*.py

say "self-check: mutable_bench + apply; match_indices; opp side preserved; identity Side rebuild"
"$PY" -u - << 'PY' > "$OUT/selfcheck.log" 2>&1 || fail "self-check rc $? (tail: $(tail -n 20 "$OUT/selfcheck.log" | tr '\n' ' '))"
import os, sys, random, asyncio
sys.path.insert(0, os.environ["K1_FASTENV_SCRIPTS"])
sys.path.insert(0, "/vol/bitbucket/fr1226/porygon-ws-netv2/runs/k1-incumbent-r6/code")
import netsearch_study as ST
from k1_audit import mutable_bench, _plan, _apply, match_indices, _engine_fp
import poke_engine as pe
assert match_indices([1, None, 3], [1, 2, None]) == [0]
assert match_indices([1, 2, 3], [1, None, 3]) == [0, 2]
NS, S, R = ST.setup("gen9randombattle")

def opp_fp(state_str):
    st = pe.State.from_string(state_str)
    s2 = st.side_two
    return tuple((str(m.id), int(m.hp), str(m.ability), str(m.item),
                  tuple(str(mv.id) for mv in m.moves)) for m in s2.pokemon)

async def main():
    recs = ST.records(["/vol/bitbucket/fr1226/porygon-ws-data/datasets/searchlabels/records/gen9randombattle/part-00006.jsonl.gz"], "6771931", 8281205)
    for rec in recs[:20]:
        chosen = ST.targets(rec, 2, 8281205)
        async for d, battle, first, _ in ST.replay_targets(rec, R, NS, 9, chosen):
            hist = S.History(battle)
            conv = S.convert(battle, random.Random(0), first, hist)
            slots = mutable_bench(conv)
            if not slots:
                continue
            repl, n = _plan(conv, random.Random(1))
            assert n == len(slots) and n >= 1, (n, len(slots))
            alt = _apply(conv, repl)
            assert alt.state_str != conv.state_str
            assert _apply(conv, {}) is conv
            assert opp_fp(conv.state_str) == opp_fp(alt.state_str)
            b = pe.State.from_string(conv.state_str)
            a = pe.State.from_string(alt.state_str)
            ai = int(b.side_one.active_index)
            assert _engine_fp(b.side_one.pokemon[ai]) == _engine_fp(a.side_one.pokemon[ai])
            from porygon import inference
            for i in repl:
                assert inference.norm(str(b.side_one.pokemon[i].id)) == inference.norm(str(a.side_one.pokemon[i].id)), (
                    f"forme id changed {b.side_one.pokemon[i].id!r} -> {a.side_one.pokemon[i].id!r}")
                sid = conv.switch_ids[i]
                assert alt.action(f"switch {sid}") == i or alt.action(f"switch {inference.norm(str(a.side_one.pokemon[i].id))}") == i
            # identity Side rebuild preserves state_str
            st = pe.State.from_string(conv.state_str)
            s1 = st.side_one
            vsd = s1.volatile_status_durations
            new_side = pe.Side(
                pokemon=list(s1.pokemon), active_index=str(s1.active_index),
                side_conditions=s1.side_conditions, volatile_statuses=set(s1.volatile_statuses),
                volatile_status_durations=pe.VolatileStatusDurations(
                    yawn=int(getattr(vsd,"yawn",0) or 0), taunt=int(getattr(vsd,"taunt",0) or 0),
                    encore=int(getattr(vsd,"encore",0) or 0), confusion=int(getattr(vsd,"confusion",0) or 0),
                    lockedmove=int(getattr(vsd,"lockedmove",0) or 0), slowstart=int(getattr(vsd,"slowstart",0) or 0),
                ),
                wish=(int(s1.wish[0]), int(s1.wish[1])),
                future_sight=(int(s1.future_sight[0]), str(s1.future_sight[1])),
                substitute_health=int(s1.substitute_health),
                attack_boost=int(s1.attack_boost), defense_boost=int(s1.defense_boost),
                special_attack_boost=int(s1.special_attack_boost),
                special_defense_boost=int(s1.special_defense_boost),
                speed_boost=int(s1.speed_boost), accuracy_boost=int(s1.accuracy_boost),
                evasion_boost=int(s1.evasion_boost), last_used_move=str(s1.last_used_move),
                force_switch=bool(s1.force_switch), force_trapped=bool(s1.force_trapped),
                slow_uturn_move=bool(getattr(s1,"slow_uturn_move",False)),
                baton_passing=bool(getattr(s1,"baton_passing",False)),
                shed_tailing=bool(getattr(s1,"shed_tailing",False)),
                switch_out_move_second_saved_move=str(getattr(s1,"switch_out_move_second_saved_move","NONE")),
            )
            new = pe.State(side_one=new_side, side_two=st.side_two, weather=st.weather,
                weather_turns_remaining=int(st.weather_turns_remaining), terrain=st.terrain,
                terrain_turns_remaining=int(st.terrain_turns_remaining), trick_room=bool(st.trick_room),
                trick_room_turns_remaining=int(st.trick_room_turns_remaining))
            assert new.to_string() == conv.state_str
            print(f"OK private={n} tag={rec['id']}:{d.msg}")
            return
    raise SystemExit("no mutable bench in first 20 records")
asyncio.run(main())
PY
say "self-check passed"

say "smoke"
"$PY" -u "$OUT/code/k1_audit.py" --ckpt "$CKPT" --records "$RECS" --out "$OUT/smoke" \
  --decisions 1 --perms 1 --worlds 2 --workers 2 --seed "$SEED" > "$OUT/smoke.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then
  say "SMOKE FAILED rc $rc (tail: $(tail -n 20 "$OUT/smoke.log" | tr '\n' ' '))"
  echo "$(date -u +%FT%TZ) smoke failed" > "$OUT/SMOKE-FAILED"
  exit 1
fi
priv=$("$PY" -c "import json; print(json.load(open('$OUT/smoke/smoke.json'))['n_private'])")
matched=$("$PY" -c "import json; print(json.load(open('$OUT/smoke/smoke.json'))['n_matched'])")
if [ "${priv:-0}" -lt 1 ] || [ "${matched:-0}" -lt 2 ]; then
  say "SMOKE FAILED: n_private=$priv n_matched=$matched"
  echo "$(date -u +%FT%TZ) smoke n_private=$priv n_matched=$matched" > "$OUT/SMOKE-FAILED"
  exit 1
fi
say "smoke done private=$priv matched=$matched; official audit (400 decisions, 8 permutations, 8 worlds)"
"$PY" -u "$OUT/code/k1_audit.py" --ckpt "$CKPT" --records "$RECS" --out "$OUT" --official \
  --decisions 400 --perms 8 --worlds 8 --workers 4 --seed "$SEED" > "$OUT/audit.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ] && [ ! -s "$OUT/VERDICT.txt" ]; then
  fail "audit rc $rc (tail: $(tail -n 20 "$OUT/audit.log" | tr '\n' ' '))"
fi
[ -s "$OUT/VERDICT.txt" ] || fail "no verdict"
chmod a-w "$OUT/VERDICT.txt" "$OUT/metrics.json" "$OUT/rows.jsonl" 2>/dev/null || true
say "DONE: $(head -n 1 "$OUT/VERDICT.txt")"
