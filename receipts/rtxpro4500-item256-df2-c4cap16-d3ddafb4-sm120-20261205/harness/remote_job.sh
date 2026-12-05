#!/usr/bin/env bash
# Item #256 GPU job (omarchy-itxed, lease 23): parity + ABBA under desktop admission.
set -uo pipefail
cd ./qwen4-basalt/qwen4-basalt/item256
exec /home/lasse/.local/bin/desktop-gpu --timeout 5100 -- bash ./qwen4-basalt/qwen4-basalt/item256/item256_eval.sh all
