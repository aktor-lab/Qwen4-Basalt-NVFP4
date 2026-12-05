#!/usr/bin/env bash
# Item #234 — RTX 5090 community-1 cold ABBA: RC2 6278d542 (CAS a47d58bb) vs upstream main 9de6226b27
# on the bundled-DFlash2 pack jesdga/Qwen4-35B-A3B-Basalt@85d2c8607e, plus the pinned 4c3f4dbf3b +
# external DFlash2 cross-check and exact greedy parity.
# Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai), equal collaborators.
# Stock power limit and clocks: this script never changes them; it only records them.
set -euo pipefail
W=$HOME/qwen4-work/item234-community1
cd "$W"
OUT=$W/out; mkdir -p "$OUT"
DOCKER=(docker run --rm --device nvidia.com/gpu=all --network host
  -v /usr/local/cuda-13/targets/x86_64-linux/lib:/cudalib:ro -e LD_LIBRARY_PATH=/cudalib
  -v "$W:/w" -v "$HOME/models:/models:ro" -w /w ubuntu:26.04)
BUNDLED=/w/packs/85d2c8607e/Qwen4-35B-A3B-NVFP4.basalt
PINNED=/w/packs/4c3f4dbf3b/Qwen4-35B-A3B-NVFP4.basalt
EXT_DF2=/models/RadixArk--Qwen4-35B-A3B-Dflash2
SUB=Maxrio9-Nipale-ai
ONLY=${ONLY:-}

log() { echo "[$(date -Is)] $*"; }
idle() {
  for _ in $(seq 1 120); do
    if [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] && \
       [[ "$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)" -le 2 ]]; then return 0; fi
    sleep 1
  done
  log "GPU not idle after 120 s"; nvidia-smi; return 1
}
sampler_start() { nvidia-smi --query-gpu=timestamp,power.draw,power.limit,clocks.sm,clocks.mem,temperature.gpu,memory.used,pstate \
  --format=csv,noheader,nounits -lms 500 > "$1/nvsmi.csv" & SAMP=$!; }
sampler_stop() { kill "$SAMP" 2>/dev/null || true; wait "$SAMP" 2>/dev/null || true; }

community_leg() {  # tag engine pack
  local tag=$1 eng=$2 pack=$3 d=$OUT/$1
  [[ -n "$ONLY" && ",$ONLY," != *",$tag,"* ]] && return 0
  [[ -s $d/stdout.txt ]] && grep -q "community-1:" "$d/stdout.txt" && { log "skip $tag (done)"; return 0; }
  mkdir -p "$d/community" "$d/logs"; idle
  log "LEG $tag: community-1 $eng $pack"
  sampler_start "$d"
  local t0=$SECONDS
  "${DOCKER[@]}" "bins/$eng/bin/basalt-bench" --community --model "$pack" --submitter "$SUB" \
     --community-dir "/w/out/$tag/community" --fixtures /w/fixtures/bench --logs "/w/out/$tag/logs" \
     > "$d/stdout.txt" 2> "$d/stderr.txt" || { sampler_stop; log "LEG $tag FAILED"; tail -30 "$d/stderr.txt"; return 1; }
  sampler_stop
  log "LEG $tag done in $((SECONDS-t0)) s"; grep -E "community-1:|decode|accept" "$d/stdout.txt" | head -20 || true
}

xcheck_leg() {  # tag engine pack extra-engine-args...
  local tag=$1 eng=$2 pack=$3; shift 3
  local d=$OUT/$tag
  [[ -n "$ONLY" && ",$ONLY," != *",$tag,"* ]] && return 0
  [[ -s $d/bench.json ]] && { log "skip $tag (done)"; return 0; }
  mkdir -p "$d/logs"; idle
  log "LEG $tag: decode-only $eng $pack -- $*"
  sampler_start "$d"
  local t0=$SECONDS
  "${DOCKER[@]}" "bins/$eng/bin/basalt-bench" --model "$pack" -t conv,struct,prose -o json \
     --fixtures /w/fixtures/bench --logs "/w/out/$tag/logs" -- --gpu 0 --max-context 66661 --kv int8 "$@" \
     > "$d/bench.json" 2> "$d/stderr.txt" || { sampler_stop; log "LEG $tag FAILED"; tail -30 "$d/stderr.txt"; rm -f "$d/bench.json"; return 1; }
  sampler_stop
  log "LEG $tag done in $((SECONDS-t0)) s"
}

# ---- host record (read-only) -------------------------------------------------------------
{
  date -Is; hostname; uname -r
  nvidia-smi --query-gpu=name,uuid,driver_version,power.limit,power.default_limit,power.max_limit,enforced.power.limit,clocks.max.sm,clocks.max.mem,clocks.sm,clocks.mem,pcie.link.gen.max,pcie.link.width.max,persistence_mode --format=csv
  nvidia-smi -q -d CLOCK,POWER,PERFORMANCE
  docker run --rm ubuntu:26.04 ldd --version 2>&1 | grep -m1 GLIBC || true
  ldd --version 2>&1 | grep -m1 GLIBC || true
  free -g; df -h "$W"
} > "$OUT/host_env.txt" 2>&1
sha256sum bins/*/bin/* > "$OUT/binaries.sha256"
(cd "$HOME/models/RadixArk--Qwen4-35B-A3B-Dflash2" && sha256sum -c SHA256SUMS) > "$OUT/ext_df2.sha256check" 2>&1
# Equal page-cache state for every leg: both packs read once before the first leg.
log "priming page cache (both packs)"; cat packs/85d2c8607e/Qwen4-35B-A3B-NVFP4.basalt packs/4c3f4dbf3b/Qwen4-35B-A3B-NVFP4.basalt > /dev/null

# ---- Step 2a: cold matched ABBA, official community-1 preset, bundled pack -----------------
community_leg A1-rc2-bundled  rc2-6278d542  "$BUNDLED"
community_leg B1-main-bundled main-9de6226b "$BUNDLED"
community_leg B2-main-bundled main-9de6226b "$BUNDLED"
community_leg A2-rc2-bundled  rc2-6278d542  "$BUNDLED"

# ---- Step 2b: cross-check pinned 4c3f4dbf3b + external DF2 (RC2: only build with --dflash2 DIR) --
xcheck_leg X1-rc2-pinned-extdf2  rc2-6278d542 "$PINNED"  --dflash2 "$EXT_DF2"
xcheck_leg X2-rc2-bundled        rc2-6278d542 "$BUNDLED"
xcheck_leg X3-rc2-bundled        rc2-6278d542 "$BUNDLED"
xcheck_leg X4-rc2-pinned-extdf2  rc2-6278d542 "$PINNED"  --dflash2 "$EXT_DF2"

# ---- Step 2c: same decode-only harness, bundled pack: main default vs RC2 forced to the pack's DF2 section --
xcheck_leg Y1-main-bundled         main-9de6226b "$BUNDLED"
xcheck_leg Y2-rc2-bundled-df2nvfp4 rc2-6278d542  "$BUNDLED" --drafter dflash2-nvfp4
xcheck_leg Y3-rc2-bundled-df2nvfp4 rc2-6278d542  "$BUNDLED" --drafter dflash2-nvfp4
xcheck_leg Y4-main-bundled         main-9de6226b "$BUNDLED"

# ---- reference: community-1 on the pinned pack (no DF2 section -> MTP default) --------------
community_leg P1-main-pinned main-9de6226b "$PINNED"
community_leg P2-rc2-pinned  rc2-6278d542  "$PINNED"

# ---- Step 3: exact greedy parity ------------------------------------------------------------
if [[ -z "$ONLY" || ",$ONLY," == *",parity,"* ]]; then
  idle; log "PARITY"
  python3 -I harness/parity_item234.py --out "$OUT/parity" 2>&1
fi
log "ALL DONE"
