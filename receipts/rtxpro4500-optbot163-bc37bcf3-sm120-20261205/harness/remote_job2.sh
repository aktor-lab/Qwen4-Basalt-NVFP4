#!/usr/bin/env bash
# Internal run GPU job (RTX PRO 4500 box, lease 24): parity + ABBA rerun (desktop gpu-process idle-check fix) under desktop admission.
set -uo pipefail
cd <work>
exec <work>/.local/bin/desktop-gpu --timeout 9000 -- bash <work>/eval-162024.sh parity,abba
