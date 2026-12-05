#!/usr/bin/env bash
# Internal run driver on DGX Spark #6 (GB10 sm_121a). MODE=parity: Tier-1 exact parity legs. MODE=abba: cold A1 -> B1 -> A2
# --profile iterate (8K calibrated, code+structured, 200 tok, 2 reps) at c=1,4,8 on bundled-DF2 pack 85d2c8607e.
# A = RC2 6278d542 (CAS 717907b3), B = d3ddafb4 (RC2 + auto dflash2-nvfp4 default). Resume-safe (skips finished legs).
# Stock clocks/power: never changed, only recorded. Lasse (Maxrio9) & Niklas Lenz (Nipale-ai), equal collaborators.
set -u
I="<work>/qwen4-work/run"; H="$I/h"; OUT="$I/out"; MODE=${MODE:?MODE=parity|abba}
mkdir -p "$OUT/sysstate"
idle() {
  local b; b=$(pgrep -a -f 'nvcc|cc1plus|cmake --build|ptxas|cicc' | grep -v pgrep || true)
  [[ -n $b ]] && { echo "ABORT: competing CPU build: $b" >&2; exit 3; }
  [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] || { echo "ABORT: GPU busy" >&2; nvidia-smi; exit 3; }
}
{ date -Is; hostname; uname -r; nvidia-smi -q -d CLOCK,POWER,PERFORMANCE; free -g; } > "$OUT/sysstate/host_env_$MODE.txt" 2>&1
sha256sum "$I"/bin/a/basalt "$I"/bin/b/basalt > "$OUT/binaries.sha256"
echo "$(date -Is) priming page cache (bundled pack)"; cat "$I/packs/85d2c8607e/Qwen4-35B-A3B-NVFP4.basalt" > /dev/null
if [[ $MODE == parity ]]; then
  idle; echo "$(date -Is) PARITY"
  python3 -I "$H/parity253.py" --out "$OUT/parity"; rc=$?
  echo "$(date -Is) PARITY rc=$rc"; exit $rc
fi
for leg in A1 B1 A2; do
  d="$OUT/abba/$leg"
  if [[ -f $d/leg_summary.json ]] && grep -q '"rc": 0' "$d/leg_summary.json"; then echo "skip $leg"; continue; fi
  idle; mkdir -p "$d"
  echo "$(date -Is) START $leg loadavg=$(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "$OUT/sysstate/legs.log"
  python3 "$H/run_arm253.py" --out-dir "$d" --side "${leg:0:1}" --leg-name "$leg"; rc=$?
  echo "$(date -Is) END $leg rc=$rc" | tee -a "$OUT/sysstate/legs.log"
  [[ $rc -ne 0 ]] && { tail -20 "$d/bench.log" "$d/server.log"; exit $rc; }
  python3 - "$d/leg_summary.json" <<'PY'
import json,sys; s=json.load(open(sys.argv[1])); t=s["telemetry"]
print(s["leg"], "rows", t["timed_rows_parsed"], "/", t["timed_rows_expected"], "drafter:", t["drafter_lines"][:2])
for k,v in t["by_cell"].items(): print(" ", k, v)
PY
  sleep 5
done
nvidia-smi -q -d CLOCK,POWER > "$OUT/sysstate/stock-clocks-end.txt" 2>&1
echo "$(date -Is) ABBA ALLDONE"
