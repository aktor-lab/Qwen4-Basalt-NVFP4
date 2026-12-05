#!/usr/bin/env bash
# Internal run driver (DGX Spark #1 GB10): parity-first (fail fast) -> cold DFlash2 ABBA qualify + short c=4. Resume-safe.
set -u
I="<work>/qwen4-work/run"; PY="$HOME/.venvs/sgbench/bin/python"
cd "$I" || exit 2
mkdir -p "$I/sysstate"
nvidia-smi -q -d CLOCK,POWER > "$I/sysstate/stock-clocks-start.txt" 2>&1
for s in cap16 def8 spec0; do
  echo "$(date -Is) parity $s"; "$PY" "$I/h/parity265.py" $s || { echo "PARITY FAIL $s"; exit 10; }
done
"$PY" - <<'PY' || { echo "CROSS-MODE FAIL"; exit 12; }
import json, pathlib
I = pathlib.Path.home() / "qwen4-work/run/parity"
s0 = json.loads((I / "spec0/summary.json").read_text()); s8 = json.loads((I / "cap16/summary.json").read_text())
n = min(len(s0["token_ids"]), len(s8["token_ids"])); eq = s0["token_ids"][:n] == s8["token_ids"][:n]
(I / "cross_mode.json").write_text(json.dumps({"compared_tokens": n, "cells": "c1(5 streams),c4,c8", "cand_spec8_eq_cand_spec0": eq}, indent=2) + "\n")
print("cross-mode cand spec8==spec0", eq, n); raise SystemExit(0 if eq else 1)
PY
echo "$(date -Is) ABBA"; bash "$I/h/abba265.sh" || exit $?
nvidia-smi -q -d CLOCK,POWER > "$I/sysstate/stock-clocks-end.txt" 2>&1
echo "$(date -Is) internal run ALLDONE"
