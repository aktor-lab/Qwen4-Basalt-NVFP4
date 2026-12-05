#!/usr/bin/env bash
# Item #258 GPU job (omarchy-itxed, lease 24): parity + ABBA rerun (desktop gpu-process idle-check fix) under desktop admission.
set -uo pipefail
cd ./qwen4-basalt/qwen4-basalt/item258
exec /home/lasse/.local/bin/desktop-gpu --timeout 9000 -- bash ./qwen4-basalt/qwen4-basalt/item258/item258_eval.sh parity,abba
