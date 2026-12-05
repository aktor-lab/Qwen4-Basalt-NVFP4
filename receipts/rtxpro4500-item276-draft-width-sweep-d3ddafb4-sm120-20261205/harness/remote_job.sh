#!/usr/bin/env bash
# Item #276 GPU job (omarchy-itxed, lease 25): parity + per-arm draft-width sweep under desktop admission.
set -uo pipefail
cd $HOME/item276
exec /home/lasse/.local/bin/desktop-gpu --timeout 6600 -- bash $HOME/item276/item276_eval.sh all
