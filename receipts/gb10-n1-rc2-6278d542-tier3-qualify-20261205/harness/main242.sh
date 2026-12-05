#!/usr/bin/env bash
# Item #242 driver: parity-first (fail fast) -> cold ABBA qualify. Resume-safe.
set -u
I="$HOME/qwen4-work/item242"; PY="$HOME/.venvs/sgbench/bin/python"
cd "$I" || exit 2
[[ -f $I/cal-cache.json ]] || cp "$HOME/qwen4/db228/cal-cache.json" "$I/cal-cache.json"
nvidia-smi -q -d CLOCK,POWER > "$I/sysstate/stock-clocks-start.txt" 2>&1
echo "$(date -Is) parity spec0"; "$PY" "$I/h/parity242.py" spec0 || { echo "PARITY FAIL spec0"; exit 10; }
echo "$(date -Is) parity spec8"; "$PY" "$I/h/parity242.py" spec8 || { echo "PARITY FAIL spec8"; exit 11; }
"$PY" - <<'PY' || { echo "CROSS-MODE FAIL"; exit 12; }
import json, pathlib
I = pathlib.Path.home() / "qwen4-work/item242/parity"
s0 = json.loads((I / "spec0/summary.json").read_text()); s8 = json.loads((I / "spec8/summary.json").read_text())
n = len(s8["token_ids"]); eq = s0["token_ids"][:n] == s8["token_ids"]
(I / "cross_mode.json").write_text(json.dumps({"compared_tokens": n, "cells": "c1(5 streams),c4,c8", "spec8_eq_spec0": eq}, indent=2) + "\n")
print("cross-mode spec8==spec0", eq, n); raise SystemExit(0 if eq else 1)
PY
echo "$(date -Is) ABBA"; bash "$I/h/abba242.sh" || exit $?
nvidia-smi -q -d CLOCK,POWER > "$I/sysstate/stock-clocks-end.txt" 2>&1
echo "$(date -Is) ITEM242 ALLDONE"
