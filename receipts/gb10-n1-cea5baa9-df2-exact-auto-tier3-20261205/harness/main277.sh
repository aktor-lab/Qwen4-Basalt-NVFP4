#!/usr/bin/env bash
# Internal run driver (DGX Spark #1 GB10): parity-first (candidate contract fails fast; RC2 cross-binary recorded) -> cold DF2+Plain ABBA qualify. Resume-safe.
set -u
I="<work>/qwen4-work/run"; PY="$HOME/.venvs/sgbench/bin/python"
cd "$I" || exit 2
mkdir -p "$I/sysstate" "$I/parity"
nvidia-smi -q -d CLOCK,POWER > "$I/sysstate/stock-clocks-start.txt" 2>&1
echo "$(date -Is) parity cand"; "$PY" "$I/h/parity277.py" cand || { echo "PARITY FAIL cand"; exit 10; }
echo "$(date -Is) parity rc2"; "$PY" "$I/h/parity277.py" rc2 || { echo "PARITY rc2 harness error"; exit 11; }
[[ "${PARITY_ONLY:-0}" == 1 ]] && { echo "$(date -Is) PARITY_ONLY DONE"; exit 0; }
echo "$(date -Is) ABBA"; bash "$I/h/abba277.sh" || exit $?
nvidia-smi -q -d CLOCK,POWER > "$I/sysstate/stock-clocks-end.txt" 2>&1
echo "$(date -Is) internal run ALLDONE"
