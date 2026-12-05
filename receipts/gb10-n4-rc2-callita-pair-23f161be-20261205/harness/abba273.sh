#!/usr/bin/env bash
# Item #273 cold matched A1->B1->B2->A2 ABBA on DGX Spark #4 (GB10 sm_121a):
#   A = Unified RC2 6278d542 (CAS 717907b3)
#   B = Stacked CallitaCrushes MIT pair 23f161be (default-on q80p_center_seed + batch_vhead_screen)
#   Workloads: prose,code,conv,structured (per-workload gating; skip prefill)
#   Modes: df2 (c=1,4,8) and plain (c=1,4,8)
set -u
MODE_FILTER="${1:-all}"
I="$HOME/item273"
PY="$HOME/item153/venv/bin/python"
WORKLOADS="prose,code,conv,structured"
mkdir -p "$I/abba" "$I/sysstate"

# Pre-seed cal-cache.json so ALL 4 workloads (prose, code, conv, structured) are cached before A1
# (guarantees identical probe_calls=0 on A1, B1, B2, A2).
if [[ ! -f "$I/cal-cache.json" && -f "$HOME/item225/cal-cache.json" ]]; then
  cp "$HOME/item225/cal-cache.json" "$I/cal-cache.json"
fi
need_preseed=0
if [[ ! -f "$I/cal-cache.json" ]]; then
  need_preseed=1
else
  for wl in prose code conv structured; do
    if ! grep -q "\"${wl}\"" "$I/cal-cache.json"; then
      need_preseed=1
    fi
  done
fi
if [[ "$need_preseed" == "1" ]]; then
  echo "$(date -Is) START preseed cal-cache.json for $WORKLOADS" | tee -a "$I/sysstate/legs.log"
  bash "$I/h/guarded273.sh" "preseed_cal" "$PY" "$I/h/run_arm273.py" \
    --out-dir "$I/abba/preseed_cal" \
    --side rc2 \
    --mode plain \
    --leg-name preseed_cal \
    --workloads "$WORKLOADS" \
    --preseed-only
  rc_pre=$?
  echo "$(date -Is) END preseed_cal rc=$rc_pre" | tee -a "$I/sysstate/legs.log"
  if [[ $rc_pre -ne 0 ]]; then
    exit $rc_pre
  fi
  sleep 5
fi

rc_all=0
if [[ "$MODE_FILTER" == "all" ]]; then
  MODES=(df2 plain)
else
  MODES=("$MODE_FILTER")
fi

for mode in "${MODES[@]}"; do
  CONCS="1,4,8"
  MAX_RUN="8"
  for leg in a1 b1 b2 a2; do
    name="${mode}_${leg}"
    if [[ -f "$I/abba/$name/leg_summary.json" ]] && grep -q '"rc": 0' "$I/abba/$name/leg_summary.json"; then
      echo "skip $name (done rc=0)"
      continue
    fi
    builds=$(pgrep -a -f 'nvcc|cc1plus|ninja|cmake|ptxas|cicc' | grep -v pgrep || true)
    if [[ -n "$builds" ]]; then
      echo "ABORT: competing CPU build during $name: $builds" >&2
      exit 3
    fi
    gpuapps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c '[0-9]' || true)
    if [[ "$gpuapps" != "0" ]]; then
      echo "ABORT: $gpuapps foreign GPU compute apps before $name" >&2
      exit 4
    fi
    side="rc2"; [[ "$leg" == b* ]] && side="cand"
    echo "$(date -Is) START $name (side=$side mode=$mode c=$CONCS wl=$WORKLOADS) loadavg=$(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "$I/sysstate/legs.log"
    bash "$I/h/guarded273.sh" "abba_$name" "$PY" "$I/h/run_arm273.py" \
      --out-dir "$I/abba/$name" \
      --side "$side" \
      --mode "$mode" \
      --leg-name "$name" \
      --concurrency "$CONCS" \
      --workloads "$WORKLOADS" \
      --max-running "$MAX_RUN"
    rc=$?
    echo "$(date -Is) END $name rc=$rc" | tee -a "$I/sysstate/legs.log"
    if [[ $rc -ne 0 ]]; then
      rc_all=$rc
      exit $rc_all
    fi
    sleep 5
  done
done
exit $rc_all
