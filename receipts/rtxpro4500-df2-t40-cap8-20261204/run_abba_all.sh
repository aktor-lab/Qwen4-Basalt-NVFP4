#!/usr/bin/env bash
set -uo pipefail
W=<WORK_DIR>/qwen4-basalt/item79-df2t40cap8
for BR in ctx8k ctx32k; do
  for L in "B1_t8 t8" "C1_t40cap8 t40cap8" "C2_t40cap8 t40cap8" "B2_t8 t8"; do
    set -- $L
    ~/.local/bin/desktop-gpu --timeout 3000 -- $W/run_abba_leg.sh $BR $1 $2; rc=$?
    echo "[rc=$rc] $BR/$1"; [[ $rc -eq 0 ]] || { echo ABBA_ABORT; exit $rc; }
  done
done
echo ABBA_ALL_DONE
