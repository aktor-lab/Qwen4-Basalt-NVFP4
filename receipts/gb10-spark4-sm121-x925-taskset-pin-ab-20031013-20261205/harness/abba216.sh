#!/usr/bin/env bash
# Item #216: cold matched A1->B1->B2->A2 for DFlash2 (--spec 8) and Plain (--spec 0).
# A = unpinned, B = taskset -c 5-9,15-19 (Grace Cortex-X925, verified via lscpu -e).
set -u
I="$HOME/item216"
PY="$HOME/item153/venv/bin/python"
PIN="5-9,15-19"
mkdir -p "$I/abba" "$I/sysstate"
lscpu -e > "$I/sysstate/lscpu_e.txt"
sha256sum "$HOME/cas/49680e7aa98dc5d54abd0cd55dd566057b23d88b129c7abac931cd9796ba0ae8/basalt" > "$I/sysstate/binary.sha256"
rc_all=0
for mode in df2 plain; do
  for leg in a1 b1 b2 a2; do
    name="${mode}_${leg}"
    [[ -f "$I/abba/$name/leg_summary.json" ]] && { echo "skip $name (done)"; continue; }
    builds=$(pgrep -a -f 'nvcc|cc1plus|ninja|cmake|ptxas|cicc' | grep -v pgrep || true)
    if [[ -n "$builds" ]]; then echo "ABORT: competing CPU build during $name: $builds"; exit 3; fi
    gpuapps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
    if [[ "$gpuapps" != "0" ]]; then echo "ABORT: $gpuapps foreign GPU compute apps before $name"; exit 4; fi
    echo "$(date -Is) $name loadavg=$(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "$I/sysstate/legs.log"
    pin=""; [[ $leg == b* ]] && pin="$PIN"
    bash "$I/h/guarded216.sh" "abba_$name" "$PY" "$I/h/run_arm216.py" \
      --out-dir "$I/abba/$name" --mode "$mode" --pin "$pin" --leg-name "$name"
    rc=$?
    echo "$(date -Is) $name rc=$rc" | tee -a "$I/sysstate/legs.log"
    [[ $rc -ne 0 ]] && rc_all=$rc
    sleep 5
  done
done
exit $rc_all
