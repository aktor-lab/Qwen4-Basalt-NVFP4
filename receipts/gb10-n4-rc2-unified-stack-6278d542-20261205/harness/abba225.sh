#!/usr/bin/env bash
# Item #225 cold matched A1->B1->B2->A2 ABBA on DGX Spark #4 (GB10 sm_121a):
#   - DFlash2 (--spec 8 --dflash2): c=1,4,8 (--max-running 8)
#   - Plain (--spec 0):             c=1,4,8,16,32 (--max-running 32)
# A = RC1 4e74c440, B = Unified RC2 6278d542
# Mode arg optional: "df2", "plain", or "all" (default: all)
set -u
MODE_FILTER="${1:-all}"
I="$HOME/item225"
PY="$HOME/item153/venv/bin/python"
mkdir -p "$I/abba" "$I/sysstate"

if [[ ! -f "$I/cal-cache.json" && -f "$HOME/item216/cal-cache.json" ]]; then
  cp "$HOME/item216/cal-cache.json" "$I/cal-cache.json"
fi

rc_all=0
if [[ "$MODE_FILTER" == "all" ]]; then
  MODES=(df2 plain)
else
  MODES=("$MODE_FILTER")
fi

for mode in "${MODES[@]}"; do
  if [[ "$mode" == "df2" ]]; then
    CONCS="1,4,8"
    MAX_RUN="8"
  else
    CONCS="1,4,8,16,32"
    MAX_RUN="32"
  fi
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
    side="base"; [[ "$leg" == b* ]] && side="cand"
    echo "$(date -Is) START $name (side=$side mode=$mode c=$CONCS) loadavg=$(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "$I/sysstate/legs.log"
    bash "$I/h/guarded225.sh" "abba_$name" "$PY" "$I/h/run_arm225.py" \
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
