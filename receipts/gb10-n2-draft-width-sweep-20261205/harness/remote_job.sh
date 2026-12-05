#!/usr/bin/env bash
# Item #286 GPU job (DGX Spark #2, lease 25): parity-first + per-arm draft-width sweep (needs_build=false).
set -uo pipefail
cd $HOME/qwen4-work/item286
exec bash $HOME/qwen4-work/item286/eval-146630.sh all
