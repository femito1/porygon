# densetera mode helpers (council dense-tera-20261206).
# Sourced/inlined into netv2.env; config hash is substituted by build_env.py.
NV2_DTT_CONFIG_SHA="@CONFIG_SHA@"
DTT_TRAIN=100000000
DTT_CD=5000000
DTT_KLMON=2000000
DTT_SEED=82636061
DTT_CD_SEED=82636062

nv2_dtt_sha256() { { sha256sum < "$1" 2>/dev/null || return 0; } | awk '{print $1}'; }

nv2_dtt_say() {
  local d="$NV2/council/dense-tera-20261206"
  [ -d "$d" ] || mkdir -p "$d" || return 1
  printf '%s %s %s\n' "$(date -u +%FT%T)" "${SLURM_JOB_ID:-}" "$*" >> "$d/STATUS" || return 1
  if [ -n "${LOCAL:-}" ] && [ -d "$LOCAL/run" ]; then
    printf '%s DTT: %s\n' "$(date -u +%T)" "$*" >> "$LOCAL/run/train.log" || return 1
  fi
  return 0
}

nv2_dtt_fail() {
  local d="$NV2/council/dense-tera-20261206"
  [ -d "$d" ] || mkdir -p "$d" || return 1
  printf '%s %s %s\n' "$(date -u +%FT%T)" "${SLURM_JOB_ID:-}" "$*" >> "$d/FAILED" || return 1
  nv2_dtt_say "FAILED: $*"
}

nv2_dtt_no_placeholder() {
  case $1 in
    ""|*TBD*|*TODO*|*PLACEHOLDER*|*CHANGEME*|*XXX*|*\<*|*\>*) return 1 ;;
  esac
  return 0
}

nv2_dtt_load_config() {
  local d="$NV2/council/dense-tera-20261206" cfg sha
  NV2_DTT="$d"
  cfg="$d/CONFIG.env"
  if [ ! -f "$cfg" ] || [ ! -r "$cfg" ] || [ -w "$cfg" ]; then
    nv2_dtt_fail "CONFIG.env missing, unreadable, or writable: $cfg"
    return 1
  fi
  sha=$(nv2_dtt_sha256 "$cfg")
  if [ "${sha,,}" != "${NV2_DTT_CONFIG_SHA,,}" ]; then
    nv2_dtt_fail "CONFIG.env sha256 mismatch: got '${sha:-none}' expected '$NV2_DTT_CONFIG_SHA'"
    return 1
  fi
  DTT_PARENT="" DTT_PARENT_SHA="" DTT_S0="" DTT_POOL="" DTT_POOL_SHA="" DTT_PRE_SHA="" DTT_PY="" DTT_EVAL_JOB="" DTT_PS_SHA=""
  # shellcheck disable=SC1090
  . "$cfg" || { nv2_dtt_fail "failed to source $cfg"; return 1; }
  if ! [[ "$DTT_PS_SHA" =~ ^[0-9a-f]{64}$ ]] || [ "$(nv2_dtt_sha256 "$d/PS_BUILD.sha256")" != "$DTT_PS_SHA" ] || ! sha256sum --check "$d/PS_BUILD.sha256" > "$d/ps-check.log"; then
    nv2_dtt_fail "simulator build fingerprint mismatch"; return 1
  fi
  if [ -n "$DTT_EVAL_JOB" ] && ! [[ "$DTT_EVAL_JOB" =~ ^[1-9][0-9]*$ ]]; then
    nv2_dtt_fail "invalid evaluation job ID"; return 1
  fi
  if ! nv2_dtt_no_placeholder "$DTT_PARENT" || ! nv2_dtt_no_placeholder "$DTT_POOL" || ! nv2_dtt_no_placeholder "$DTT_PY"; then
    nv2_dtt_fail "placeholder or empty path in CONFIG.env"
    return 1
  fi
  if ! [[ "$DTT_S0" =~ ^[1-9][0-9]*$ ]] || ! [[ "$DTT_PARENT_SHA" =~ ^[0-9a-fA-F]{64}$ ]] || ! [[ "$DTT_POOL_SHA" =~ ^[0-9a-fA-F]{64}$ ]] || ! [[ "$DTT_PRE_SHA" =~ ^[0-9a-fA-F]{64}$ ]]; then
    nv2_dtt_fail "invalid DTT_S0 or SHA256 key in CONFIG.env"
    return 1
  fi
  if [ ! -s "$d/PREREG.txt" ] || [ -w "$d/PREREG.txt" ] || [ "$(nv2_dtt_sha256 "$d/PREREG.txt")" != "${DTT_PRE_SHA,,}" ]; then
    nv2_dtt_fail "PREREG.txt missing, writable, or sha256 mismatch"
    return 1
  fi
  if [ ! -f "$DTT_PARENT" ] || [ -w "$DTT_PARENT" ] || [ "$(nv2_dtt_sha256 "$DTT_PARENT")" != "${DTT_PARENT_SHA,,}" ]; then
    nv2_dtt_fail "DTT_PARENT missing, writable, or sha256 mismatch: $DTT_PARENT"
    return 1
  fi
  if [ ! -d "$DTT_POOL" ] || [ -e "$DTT_POOL/FAILED" ] || [ ! -f "$DTT_POOL/COMPLETE" ] || [ ! -s "$DTT_POOL/manifest.json" ] || [ "$(nv2_dtt_sha256 "$DTT_POOL/manifest.json")" != "${DTT_POOL_SHA,,}" ]; then
    nv2_dtt_fail "DTT_POOL missing COMPLETE or manifest.json sha256 mismatch: $DTT_POOL"
    return 1
  fi
  if [ ! -x "$DTT_PY" ]; then
    nv2_dtt_fail "DTT_PY missing or not executable: $DTT_PY"
    return 1
  fi
  return 0
}

nv2_dtt_steps() {
  local f=$1 n=""
  case $f in
    "${DTT_PARENT:-/nonexistent}") n=${DTT_S0:-0} ;;
    */checkpoints/ckpt_*.pt)
      n=${f##*/ckpt_}; n=${n%.pt}
      case $n in ""|*[!0-9]*) n="" ;; *) n=$((10#$n)) ;; esac ;;
    */branch-*.pt)
      n=${f##*/branch-}; n=${n%.pt}
      case $n in ""|*[!0-9]*) n="" ;; *) n=$((10#$n)) ;; esac ;;
    */final_model.pt)
      n=$({ grep -oE 'saved final_model.pt at [0-9,]+ steps' "${f%/final_model.pt}/train.log" 2>/dev/null || true; } | tail -n 1 | tr -dc 0-9) ;;
  esac
  printf '%s\n' "${n:-0}"
}

nv2_dtt_newest() {
  local lin=$1 best="" best_s=0 f s
  for f in \
    "${LOCAL:-/nonexistent}/run/$lin/final_model.pt" \
    "${LOCAL:-/nonexistent}/run/$lin"/checkpoints/ckpt_*.pt \
    "$NV2"/runs/*/*/"$lin"/final_model.pt \
    "$NV2"/runs/*/*/"$lin"/checkpoints/ckpt_*.pt; do
    [ -f "$f" ] || continue
    s=$(nv2_dtt_steps "$f")
    if [ "${s:-0}" -gt "$best_s" ]; then best=$f; best_s=$s; fi
  done
  printf '%s\n' "$best"
}

nv2_dtt_tomode() {
  local what=$1 modef="$NV2/runs/g9/MODE"
  if [ -f "$modef" ]; then
    cp -p "$modef" "$NV2/runs/g9/MODE.densetera" || return 1
  fi
  printf 'g9p4\n' > "$modef.tmp" && mv -f "$modef.tmp" "$modef" || return 1
  G9_MODE=g9p4
  if [ -n "${LOCAL:-}" ] && [ ! -e "$LOCAL/DEADLINE" ] && [ ! -e "$LOCAL/TMP_LOW" ]; then
    touch "$NV2/runs/g9/restart" || return 1
  fi
  nv2_dtt_say "MODE densetera $what -> g9p4 (G9P4 newest: $(nv2_dtt_newest G9P4))" || :
  return 0
}

nv2_dtt_link_pt_dir() {
  local src_dir=$1 dst_dir=$2 verify=${3:-0} f dst count=0
  mkdir -p "$dst_dir" || return 1
  for f in "$src_dir"/*.pt; do
    [ -e "$f" ] || continue
    [ -f "$f" ] && [ ! -L "$f" ] || return 1
    count=$((count + 1))
    dst="$dst_dir/${f##*/}"
    if [ -e "$dst" ] || [ -L "$dst" ]; then
      [ -f "$dst" ] && [ ! -L "$dst" ] || return 1
      [ "$f" -ef "$dst" ] || return 1
    else
      [ "$verify" = 0 ] || return 1
      ln "$f" "$dst" || return 1
    fi
  done
  [ "$count" -gt 0 ]
}

nv2_dtt_pool() {
  local lin=$1 arm=${2:-} d="$NV2_DTT/pools/$1" src marker=STARTED fixed
  src="$DTT_POOL"
  if [ -n "$arm" ]; then
    src="$NV2_DTT/pools/$arm"
    [ -f "$src/READY" ] || { nv2_dtt_fail "$lin: arm pool $src not READY"; return 1; }
  fi
  if [ -f "$d/READY" ]; then
    [ "$(cat "$d/READY")" = "$DTT_POOL_SHA ${arm:-base}" ] || { nv2_dtt_fail "$lin: wrong pool provenance"; return 1; }
    nv2_dtt_link_pt_dir "$src" "$d" 1 || { nv2_dtt_fail "$lin: persistent pool is incomplete or altered"; return 1; }
    # The trainer intentionally rotates best-*.pt; only fixed frozen opponents must persist.
    for fixed in "$src"/frozen/*.pt; do
      case ${fixed##*/} in best-*) continue;; esac
      [ -f "$fixed" ] || continue
      [ "$fixed" -ef "$d/frozen/${fixed##*/}" ] || { nv2_dtt_fail "$lin: fixed frozen opponent missing"; return 1; }
    done
    return 0
  fi
  if [ -n "$arm" ]; then marker=CD_STARTED; fi
  if [ -e "$NV2_DTT/${lin:2:1}/$marker" ] || [ -n "$(nv2_dtt_newest "$lin")" ]; then
    nv2_dtt_fail "$lin: previously started lineage lost its persistent pool; refusing base fallback"
    return 1
  fi
  nv2_dtt_link_pt_dir "$src" "$d" || { nv2_dtt_fail "$lin: pool link failed from $src to $d"; return 1; }
  if [ -d "$src/frozen" ]; then
    nv2_dtt_link_pt_dir "$src/frozen" "$d/frozen" || { nv2_dtt_fail "$lin: frozen pool link failed from $src/frozen to $d/frozen"; return 1; }
  fi
  printf '%s %s\n' "$DTT_POOL_SHA" "${arm:-base}" > "$d/READY.tmp" && mv -f "$d/READY.tmp" "$d/READY" || { nv2_dtt_fail "$lin: could not mark $d/READY"; return 1; }
  return 0
}

nv2_dtt_trips() {
  local l gt ts status
  [ -n "${LOCAL:-}" ] || return 0
  for l in DTE DTC DTEcd DTCcd; do
    for gt in "$LOCAL/run/$l/GUARD_TRIPPED" "$NV2"/runs/*/*/"$l"/GUARD_TRIPPED; do
      if [ -f "$gt" ]; then
      ts=$(date -u +%Y%m%d-%H%M%S)
      printf '%s %s %s %s\n' "$(date -u +%FT%T)" "${SLURM_JOB_ID:-}" "$l" "$(head -c 200 "$gt" | tr '\n' ' ')" >> "$NV2_DTT/TRIPPED" || return 1
      mv "$gt" "$gt.dtt-$ts" || return 1
      nv2_dtt_fail "$l: guard trip (no fallback/retry)"
      return 1
      fi
    done
    for status in "$LOCAL/run/$l/PROCESS_STATUS.json" "$NV2"/runs/*/*/"$l"/PROCESS_STATUS.json; do
      [ -f "$status" ] || continue
      if ! "$NV2_DTT_PY_STATUS" -c 'import json,sys; assert json.load(open(sys.argv[1]))["status"] in ("OK","RUNNING")' "$status"; then
        nv2_dtt_fail "$l: failed or invalid process status $status"; return 1
      fi
    done
  done
  return 0
}

nv2_dtt_finished() {
  "$DTT_PY" -c 'import json,sys; x=json.load(open(sys.argv[1])); assert x["status"]=="OK" and x["counters"]["steps"]==int(sys.argv[2])' "${1%/final_model.pt}/PROCESS_STATUS.json" "$2"
}

nv2_dtt_verify_pub() {
  local pub=$1 min_s=$2 p="" s="" h=""
  [ -s "$pub" ] || return 1
  read -r p s h < "$pub" || return 1
  [ -n "$p" ] && [[ "$s" =~ ^[0-9]+$ ]] && [ "$s" -ge "$min_s" ] && [[ "$h" =~ ^[0-9a-fA-F]{64}$ ]] || return 1
  [ -f "$p" ] && [ ! -w "$p" ] || return 1
  [ "$(nv2_dtt_sha256 "$p")" = "${h,,}" ] || return 1
  return 0
}

nv2_dtt_release_eval() {
  [ -n "${DTT_EVAL_JOB:-}" ] || return 0
  if [ -f "$NV2_DTT/EVAL_RELEASED" ]; then
    [ "$(cat "$NV2_DTT/EVAL_RELEASED")" = "$DTT_EVAL_JOB" ] || { nv2_dtt_fail "wrong released evaluation job"; return 1; }
    return 0
  fi
  scontrol release "$DTT_EVAL_JOB" || { nv2_dtt_fail "could not release evaluation job $DTT_EVAL_JOB"; return 1; }
  printf '%s\n' "$DTT_EVAL_JOB" > "$NV2_DTT/EVAL_RELEASED.tmp" && mv "$NV2_DTT/EVAL_RELEASED.tmp" "$NV2_DTT/EVAL_RELEASED" || return 1
}

nv2_dtt_hold() {
  local f s arm lin cdl b bs g gs dst n
  NV2_DTT_STAGE="" NV2_DTT_ARM=""
  NV2_DTT="$NV2/council/dense-tera-20261206"
  NV2_DTT_PY_STATUS=${DTT_PY:-python3}
  if [ -z "${LOCAL:-}" ]; then NV2_DTT_STAGE=train; NV2_DTT_ARM=E; return 1; fi
  mkdir -p "$NV2_DTT" || return 1
  nv2_dtt_trips || { nv2_dtt_tomode failed; return 1; }
  if [ -e "$NV2_DTT/FAILED" ]; then nv2_dtt_tomode failed; return 1; fi
  if [ -f "$NV2_DTT/ARMS_DONE" ]; then
    nv2_dtt_load_config && nv2_dtt_verify_pub "$NV2_DTT/E/FINAL" $((DTT_S0 + DTT_TRAIN + DTT_CD)) && nv2_dtt_verify_pub "$NV2_DTT/C/FINAL" $((DTT_S0 + DTT_TRAIN + DTT_CD)) || { nv2_dtt_fail "invalid completed finals"; nv2_dtt_tomode failed; return 1; }
    nv2_dtt_release_eval || { nv2_dtt_tomode failed; return 1; }
    nv2_dtt_tomode done; return 1
  fi
  if [ -f "$LOCAL/.dtt-launches" ]; then
    n=$(awk -v t="$(date +%s)" '$1 > t - 1800' "$LOCAL/.dtt-launches" | wc -l)
    if [ "${n:-0}" -ge 4 ]; then nv2_dtt_fail "crash loop: 4 launches within 30 min"; nv2_dtt_tomode failed; return 1; fi
  fi
  nv2_dtt_load_config || { nv2_dtt_tomode failed; return 1; }
  if [ ! -f "$NV2_DTT/G9P4-PARK.txt" ]; then
    f=$(nv2_dtt_newest G9P4)
    {
      printf 'G9-P4 parked by pointer for council dense-tera-20261206 at %s in job %s.\n' "$(date -u +%FT%T)" "${SLURM_JOB_ID:-}"
      printf 'newest G9P4 state: %s (%s steps)\n' "$f" "$(nv2_dtt_steps "$f")"
    } > "$NV2_DTT/G9P4-PARK.txt.tmp" && mv -f "$NV2_DTT/G9P4-PARK.txt.tmp" "$NV2_DTT/G9P4-PARK.txt" || { nv2_dtt_fail "could not write G9P4-PARK.txt"; nv2_dtt_tomode failed; return 1; }
  fi
  for arm in E C; do
    lin="DT$arm"; cdl="DT${arm}cd"; dst="$NV2_DTT/$arm"
    if [ -e "$dst/FINAL" ]; then
      nv2_dtt_verify_pub "$dst/FINAL" $((DTT_S0 + DTT_TRAIN + DTT_CD)) || { nv2_dtt_fail "arm $arm: corrupt or missing FINAL"; nv2_dtt_tomode failed; return 1; }
      continue
    fi
    f=$(nv2_dtt_newest "$lin"); s=$DTT_S0
    if [ -n "$f" ]; then s=$(nv2_dtt_steps "$f"); fi
    if [ "$s" -lt $((DTT_S0 + DTT_TRAIN)) ]; then
      nv2_dtt_pool "$lin" || { nv2_dtt_tomode failed; return 1; }
      NV2_DTT_STAGE=train; NV2_DTT_ARM=$arm; return 1
    fi
    mkdir -p "$dst" || { nv2_dtt_fail "arm $arm: mkdir $dst failed"; nv2_dtt_tomode failed; return 1; }
    if [ ! -e "$dst/BRANCH" ]; then
      case $f in */$lin/final_model.pt) ;; *) nv2_dtt_fail "arm $arm: cap state not final_model.pt ('$f', $s steps)"; nv2_dtt_tomode failed; return 1 ;; esac
      nv2_dtt_finished "$f" "$s" || { nv2_dtt_fail "arm $arm: cap final lacks successful process completion"; nv2_dtt_tomode failed; return 1; }
      b="$dst/branch-$(printf %011d "$s").pt"
      cp -p "$f" "$b.tmp" && mv -f "$b.tmp" "$b" && chmod a-w "$b" && \
        printf '%s %s %s\n' "$b" "$s" "$(nv2_dtt_sha256 "$b")" > "$dst/BRANCH.tmp" && mv -f "$dst/BRANCH.tmp" "$dst/BRANCH" || \
        { nv2_dtt_fail "arm $arm: could not publish branch point $f"; nv2_dtt_tomode failed; return 1; }
      nv2_dtt_say "arm $arm: branch $b ($s steps)" || :
    else
      nv2_dtt_verify_pub "$dst/BRANCH" $((DTT_S0 + DTT_TRAIN)) || { nv2_dtt_fail "arm $arm: corrupt or missing BRANCH"; nv2_dtt_tomode failed; return 1; }
    fi
    read -r _ bs _ < "$dst/BRANCH" || { nv2_dtt_fail "arm $arm: bad BRANCH"; nv2_dtt_tomode failed; return 1; }
    g=$(nv2_dtt_newest "$cdl"); gs=0
    if [ -n "$g" ]; then gs=$(nv2_dtt_steps "$g"); fi
    if [ "$gs" -lt $((bs + DTT_CD)) ]; then
      nv2_dtt_pool "$cdl" "$lin" || { nv2_dtt_tomode failed; return 1; }
      NV2_DTT_STAGE=cooldown; NV2_DTT_ARM=$arm; return 1
    fi
    case $g in */$cdl/final_model.pt) ;; *) nv2_dtt_fail "arm $arm: cooldown state not final_model.pt ('$g', $gs steps)"; nv2_dtt_tomode failed; return 1 ;; esac
    nv2_dtt_finished "$g" "$gs" || { nv2_dtt_fail "arm $arm: cooldown final lacks successful process completion"; nv2_dtt_tomode failed; return 1; }
    mkdir -p "$dst/final" || { nv2_dtt_fail "arm $arm: mkdir $dst/final failed"; nv2_dtt_tomode failed; return 1; }
    f="$dst/final/$(printf %011d "$gs").pt"
    cp -p "$g" "$f.tmp" && mv -f "$f.tmp" "$f" && chmod a-w "$f" && \
      printf '%s %s %s\n' "$f" "$gs" "$(nv2_dtt_sha256 "$f")" > "$dst/FINAL.tmp" && mv -f "$dst/FINAL.tmp" "$dst/FINAL" || \
      { nv2_dtt_fail "arm $arm: could not publish final $g"; nv2_dtt_tomode failed; return 1; }
    if [ -f "${g%/final_model.pt}/train.log" ]; then
      cp -p "${g%/final_model.pt}/train.log" "$dst/cooldown-train.log.tmp" && mv -f "$dst/cooldown-train.log.tmp" "$dst/cooldown-train.log" || \
        { nv2_dtt_fail "arm $arm: could not copy cooldown train.log"; nv2_dtt_tomode failed; return 1; }
    fi
    nv2_dtt_say "arm $arm: final $f ($gs steps)" || :
  done
  { cat "$NV2_DTT/E/FINAL" "$NV2_DTT/C/FINAL"; } > "$NV2_DTT/ARMS_DONE.tmp" && mv -f "$NV2_DTT/ARMS_DONE.tmp" "$NV2_DTT/ARMS_DONE" && chmod a-w "$NV2_DTT/ARMS_DONE" || \
    { nv2_dtt_fail "could not publish ARMS_DONE"; nv2_dtt_tomode failed; return 1; }
  nv2_dtt_say "both arms done (ARMS_DONE)" || :
  nv2_dtt_release_eval || { nv2_dtt_tomode failed; return 1; }
  nv2_dtt_tomode done
  return 1
}

nv2_dtt_rearm() {
  local f="${LOCAL:-/nonexistent}/.dtt-launches" now
  [ -n "${LOCAL:-}" ] || return 0
  # slurm_train_v2 sources config before CPU discovery, then again before launch.
  [ -n "${CORES:-}" ] || return 0
  if [ -e "$LOCAL/DEADLINE" ] || [ -e "$LOCAL/TMP_LOW" ]; then return 0; fi
  now=$(date +%s)
  printf '%s\n' "$now" >> "$f" || return 1
  touch "$NV2/runs/g9/restart" || return 1
  return 0
}

nv2_dtt_config() {
  local d="$NV2/council/dense-tera-20261206" b="" bs="" bm="" resume_s
  NV2_DTT="$d"
  if [ -z "${DTT_PARENT:-}" ]; then
    if [ -n "${LOCAL:-}" ]; then
      nv2_dtt_load_config || return 1
    else
      DTT_S0=${DTT_S0:-3935015913}
      DTT_PARENT=${DTT_PARENT:-$d/parent/ckpt_03935015913.pt}
      DTT_PY=${DTT_PY:-$NV2/bin/py-densetera}
    fi
  fi
  PY=$DTT_PY
  NV2_DTT_OPP="--snapshot-cache 72"
  if [ "${NV2_GPU_MIB:-0}" -ge 40000 ]; then NV2_DTT_OPP="--snapshot-cache 512 --stacked-opp"; fi
  NV2_DTT_FLAG=""
  if [ "${NV2_DTT_ARM:-E}" = E ]; then NV2_DTT_FLAG=" --dense-tera-targets"; fi
  NV2_DTT_SEEDX=""
  if [ "${NV2_DTT_STAGE:-train}" = cooldown ]; then
    NV2_DTT_L="DT${NV2_DTT_ARM}cd"
    read -r b bs bm < "$NV2_DTT/$NV2_DTT_ARM/BRANCH" || return 1
    nv2_lineage_dirs "$NV2_DTT_L" ""
    NV2_DTT_R=$(nv2_dtt_newest "$NV2_DTT_L")
    if [ -z "$NV2_DTT_R" ]; then NV2_DTT_R=$b; fi
    TOTAL=$((bs + DTT_CD))
    NV2_DTT_X=" --cooldown-start $bs --final-lr-frac 0.1 --guard-entropy-min 0.35"
    resume_s=$(nv2_dtt_steps "$NV2_DTT_R")
    NV2_DTT_SEEDX=" --seed $((DTT_CD_SEED + resume_s - bs))"
    if [ -n "${LOCAL:-}" ] && [ ! -f "$NV2_DTT/$NV2_DTT_ARM/CD_STARTED" ]; then
      printf '%s %s seed %s\n' "$(date -u +%FT%T)" "${SLURM_JOB_ID:-}" "$DTT_CD_SEED" > "$NV2_DTT/$NV2_DTT_ARM/CD_STARTED.tmp" && mv -f "$NV2_DTT/$NV2_DTT_ARM/CD_STARTED.tmp" "$NV2_DTT/$NV2_DTT_ARM/CD_STARTED" || return 1
    fi
  else
    NV2_DTT_L="DT${NV2_DTT_ARM:-E}"
    nv2_lineage_dirs "$NV2_DTT_L" ""
    NV2_DTT_R=$(nv2_dtt_newest "$NV2_DTT_L")
    if [ -z "$NV2_DTT_R" ]; then NV2_DTT_R=$DTT_PARENT; fi
    TOTAL=$((DTT_S0 + DTT_TRAIN))
    NV2_DTT_X=" --kl-monitor $DTT_PARENT --kl-monitor-until $((DTT_S0 + DTT_KLMON))"
    resume_s=$(nv2_dtt_steps "$NV2_DTT_R")
    NV2_DTT_SEEDX=" --seed $((DTT_SEED + resume_s - DTT_S0))"
    if [ -n "${LOCAL:-}" ] && [ ! -f "$NV2_DTT/${NV2_DTT_ARM:-E}/STARTED" ]; then
      mkdir -p "$NV2_DTT/${NV2_DTT_ARM:-E}" || return 1
      printf '%s %s seed %s\n' "$(date -u +%FT%T)" "${SLURM_JOB_ID:-}" "$DTT_SEED" > "$NV2_DTT/${NV2_DTT_ARM:-E}/STARTED.tmp" && mv -f "$NV2_DTT/${NV2_DTT_ARM:-E}/STARTED.tmp" "$NV2_DTT/${NV2_DTT_ARM:-E}/STARTED" || return 1
    fi
  fi
  FORMAT=gen9randombattle; ANCHOR=$G9_P1
  TRAIN_ARGS="--no-bf16 --n-epochs 3 --batch-size 4096 --lr 7e-5${NV2_EVAL_ASYNC:+ --eval-async} --guard-anchor-drop 0.15 --guard-entropy-rel 1.5 --guard-entropy-min 0.5 --guard-ptop-max 0.6 --kl-anchor $G9_P3 --kl-anchor-coef 0.1 --kl-anchor-decay-steps 50000000 --critic-warmup-steps 1000000 --frozen $G9_P3 --p-frozen 0.67 --p-baseline 0.08 --frozen-best --collector fastenv --fastenv-workers 8 --fastenv-battles 48 --no-overlap --n-battles 16 --pool-battles 16 $NV2_LIN_ARGS --pool-dir $NV2_DTT/pools/$NV2_DTT_L $NV2_DTT_OPP --snapshot-cache-cpu 200$NV2_DTT_FLAG$NV2_DTT_X$NV2_DTT_SEEDX --resume $NV2_DTT_R"
  nv2_dtt_say "launch arm ${NV2_DTT_ARM:-E} ${NV2_DTT_STAGE:-train} ($NV2_DTT_L): --resume $NV2_DTT_R, --total-steps $TOTAL${NV2_DTT_FLAG}${NV2_DTT_X}${NV2_DTT_SEEDX}" || :
  nv2_dtt_rearm
}
