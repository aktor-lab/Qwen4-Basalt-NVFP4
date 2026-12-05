#!/usr/bin/env bash
# Internal run GPU job (RTX PRO 4500 box, lease 25): parity + per-arm draft-width sweep under desktop admission.
set -uo pipefail
cd $HOME/run
exec <work>/.local/bin/desktop-gpu --timeout 6600 -- bash $HOME/run/eval-549231.sh all
