#!/usr/bin/env bash
# Item #258 GPU job (RTX PRO 4500 box, lease 24): parity + ABBA rerun (desktop gpu-process idle-check fix) under desktop admission.
set -uo pipefail
cd ./qwen4-basalt/qwen4-basalt/item258
exec <work>/.local/bin/desktop-gpu --timeout 9000 -- bash ./qwen4-basalt/qwen4-basalt/item258/eval-162024.sh parity,abba
