#!/usr/bin/env bash
# Internal run GPU job (RTX PRO 4500 box, lease 23): parity + ABBA under desktop admission.
set -uo pipefail
cd ./qwen4-basalt/qwen4-basalt/run
exec <work>/.local/bin/desktop-gpu --timeout 5100 -- bash ./qwen4-basalt/qwen4-basalt/run/eval-5ba760.sh all
