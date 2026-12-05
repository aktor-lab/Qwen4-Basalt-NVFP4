#!/usr/bin/env bash
# Item #264 cold matched A1->B1->B2->A2 ABBA on DGX Spark #4 (GB10 sm_121a):
#   Identical sm_121a f8139c09 binary:
#     A = baseline (--exp ...df2_c4_cap=8,df2_busy_slots=8)
#     B = promoted pair (--exp ...df2_c4_cap=8,df2_busy_slots=8,q80p_center_seed=1,batch_vhead_screen=1)
#   Modes: df2 (c=1,4,8) and plain (c=1,4,8)
set -u
MODE_FILTER="${1:-all}"
I="$HOME/item264"
PY="$HOME/item153/venv/bin/python"
mkdir -p "$I/abba" "$I/sysstate"

if [[ ! -f "$I/cal-cache.json" && -f "$HOME/item225/cal-cache.json" ]]; then
  cp "$HOME/item225/cal-cache.json" "$I/cal-cache.json"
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
    side="base"; [[ "$leg" == b* ]] && side="pair"
    echo "$(date -Is) START $name (side=$side mode=$mode c=$CONCS) loadavg=$(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "$I/sysstate/legs.log"
    bash "$I/h/guarded264.sh" "abba_$name" "$PY" "$I/h/run_arm264.py" \
      --out-dir "$I/abba/$name" \
      --side "$side" \
      --mode "$mode" \
      --leg-name "$name" \
      --concurrency "$CONCS" \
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
