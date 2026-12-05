#!/usr/bin/env bash
# Item #244 - RTX 5090 (RTX 5090 box): RC2 + auto dflash2-nvfp4 default (basalt-lab d3ddafb4, parent RC2 6278d542)
# vs upstream main 9de6226b27 (CAS a083c6d9) on the bundled-DFlash2 pack jesdga/Qwen4-35B-A3B-Basalt@85d2c8607e.
# MODE=parity: exact greedy parity (new default vs explicit --drafter dflash2-nvfp4 vs --spec 0).
# MODE=abba:   official community-1 preset, cold matched ABBA (A1 B1 B2 A2), engine defaults, no flags.
# Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai), equal collaborators.
# Stock power limit and clocks: this script never changes them; it only records them.
set -euo pipefail
W=$HOME/qwen4-work/item244-auto-df2
W234=$HOME/qwen4-work/item234-community1
cd "$W"
OUT=$W/out; mkdir -p "$OUT"
DOCKER=(docker run --rm --device nvidia.com/gpu=all --network host
  -v /usr/local/cuda-13/targets/x86_64-linux/lib:/cudalib:ro -e LD_LIBRARY_PATH=/cudalib
  -v "$W:/w" -v "$W234:/w234:ro" -w /w ubuntu:26.04)
BUNDLED=/w234/packs/85d2c8607e/Qwen4-35B-A3B-NVFP4.basalt
NEW=/w/bins/auto-df2-d3ddafb4/bin/basalt-bench
MAIN=/w234/bins/main-9de6226b/bin/basalt-bench
SUB=Maxrio9-Nipale-ai
MODE=${MODE:?MODE=parity|abba}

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

community_leg() {  # tag bench pack
  local tag=$1 bench=$2 pack=$3 d=$OUT/$1
  [[ -s $d/stdout.txt ]] && grep -q "community-1:" "$d/stdout.txt" && { log "skip $tag (done)"; return 0; }
  mkdir -p "$d/community" "$d/logs"; idle
  log "LEG $tag: community-1 $bench $pack"
  sampler_start "$d"
  local t0=$SECONDS
  "${DOCKER[@]}" "$bench" --community --model "$pack" --submitter "$SUB" \
     --community-dir "/w/out/$tag/community" --fixtures /w234/fixtures/bench --logs "/w/out/$tag/logs" \
     > "$d/stdout.txt" 2> "$d/stderr.txt" || { sampler_stop; log "LEG $tag FAILED"; tail -30 "$d/stderr.txt"; return 1; }
  sampler_stop
  log "LEG $tag done in $((SECONDS-t0)) s"
}

{
  date -Is; hostname; uname -r
  nvidia-smi --query-gpu=name,uuid,driver_version,power.limit,power.default_limit,power.max_limit,enforced.power.limit,clocks.max.sm,clocks.max.mem,clocks.sm,clocks.mem,pcie.link.gen.max,pcie.link.width.max,persistence_mode --format=csv
  nvidia-smi -q -d CLOCK,POWER,PERFORMANCE
  docker run --rm ubuntu:26.04 ldd --version 2>&1 | grep -m1 GLIBC || true
  ldd --version 2>&1 | grep -m1 GLIBC || true
  free -g; df -h "$W"
} > "$OUT/host_env_$MODE.txt" 2>&1
sha256sum bins/*/bin/* "$W234"/bins/main-9de6226b/bin/* > "$OUT/binaries.sha256"
log "priming page cache (bundled pack)"; cat "$W234/packs/85d2c8607e/Qwen4-35B-A3B-NVFP4.basalt" > /dev/null

if [[ $MODE == parity ]]; then
  idle; log "PARITY"
  python3 -I harness/parity-507a4a.py --out "$OUT/parity" 2>&1
  grep -H "drafter" "$OUT"/parity/*/engine.log | head -20 || true
elif [[ $MODE == abba ]]; then
  community_leg A1-new-default  "$NEW"  "$BUNDLED"
  community_leg B1-main-default "$MAIN" "$BUNDLED"
  community_leg B2-main-default "$MAIN" "$BUNDLED"
  community_leg A2-new-default  "$NEW"  "$BUNDLED"
  for t in A1-new-default B1-main-default B2-main-default A2-new-default; do
    echo "== $t"; grep -E "community-1:" "$OUT/$t/stdout.txt" || true
    grep -rh "drafter" "$OUT/$t/logs" 2>/dev/null | sort | uniq -c | head -5 || true
  done
fi
log "ALL DONE ($MODE)"
