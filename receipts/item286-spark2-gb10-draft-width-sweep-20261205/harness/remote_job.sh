#!/usr/bin/env bash
# Item #286 GPU job (spark2, lease 25): parity-first + per-arm draft-width sweep (needs_build=false).
set -uo pipefail
cd $HOME/qwen4-work/item286
exec bash $HOME/qwen4-work/item286/item286_eval.sh all
