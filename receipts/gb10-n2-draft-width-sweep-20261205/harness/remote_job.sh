#!/usr/bin/env bash
# Internal run GPU job (DGX Spark #2, lease 25): parity-first + per-arm draft-width sweep (needs_build=false).
set -uo pipefail
cd $HOME/qwen4-work/run
exec bash $HOME/qwen4-work/run/eval-146630.sh all
