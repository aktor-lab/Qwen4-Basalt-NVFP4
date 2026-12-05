#!/usr/bin/env bash
# Item #288 cold palindromic single-binary ABBA on DGX Spark #4 (GB10 sm_121a), RC2 6278d542 (CAS 717907b3):
#   order per mode: a1(direct) b1(mapped) c1(ram) c2(ram) b2(mapped) a2(direct)
#   A = --ple-io direct (pread), B = --ple-io mapped, C = --ple-io ram
#   Workloads: prose,code,conv,structured (per-workload gating; skip prefill); c=1,4,8; df2 + plain
set -u
MODE_FILTER="${1:-all}"
I="$HOME/item288"
PY="$HOME/item153/venv/bin/python"
WORKLOADS="prose,code,conv,structured"
mkdir -p "$I/abba" "$I/sysstate"
for wl in prose code conv structured; do
  grep -q "|8192|${wl}\"" "$I/cal-cache.json" || { echo "ABORT: cal-cache missing $wl" >&2; exit 5; }
done
if [[ "$MODE_FILTER" == "all" ]]; then MODES=(df2 plain); else MODES=("$MODE_FILTER"); fi
for mode in "${MODES[@]}"; do
  for leg in a1 b1 c1 c2 b2 a2; do
    name="${mode}_${leg}"
    if [[ -f "$I/abba/$name/leg_summary.json" ]] && grep -q '"rc": 0' "$I/abba/$name/leg_summary.json"; then
      echo "skip $name (done rc=0)"; continue
    fi
    builds=$(pgrep -a -f 'nvcc|cc1plus|ninja|cmake|ptxas|cicc' | grep -v pgrep || true)
    if [[ -n "$builds" ]]; then echo "ABORT: competing CPU build during $name: $builds" >&2; exit 3; fi
    gpuapps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c '[0-9]' || true)
    if [[ "$gpuapps" != "0" ]]; then echo "ABORT: $gpuapps foreign GPU compute apps before $name" >&2; exit 4; fi
    case "$leg" in a*) ple=direct;; b*) ple=mapped;; c*) ple=ram;; esac
    echo "$(date -Is) START $name (ple_io=$ple mode=$mode c=1,4,8 wl=$WORKLOADS) loadavg=$(cut -d' ' -f1-3 /proc/loadavg) memavail_kib=$(awk '/MemAvailable/{print $2}' /proc/meminfo)" | tee -a "$I/sysstate/legs.log"
    bash "$I/h/guarded288.sh" "abba_$name" "$PY" "$I/h/run_arm288.py" \
      --out-dir "$I/abba/$name" --ple-io "$ple" --mode "$mode" --leg-name "$name" \
      --concurrency 1,4,8 --workloads "$WORKLOADS" --max-running 8
    rc=$?
    echo "$(date -Is) END $name rc=$rc" | tee -a "$I/sysstate/legs.log"
    [[ $rc -ne 0 ]] && exit $rc
    sleep 5
  done
done
exit 0
