#!/usr/bin/env bash
# Item #276 GPU job (RTX PRO 4500 box, lease 25): parity + per-arm draft-width sweep under desktop admission.
set -uo pipefail
cd $HOME/item276
exec <work>/.local/bin/desktop-gpu --timeout 6600 -- bash $HOME/item276/eval-549231.sh all
