#!/usr/bin/env bash
# Item #286 GPU job (DGX Spark #2, lease 25): parity re-run (engine flag fix) + tier-1 fast_gate per arm.
set -uo pipefail
cd $HOME/qwen4-work/item286
rm -rf $HOME/qwen4-work/item286/parity $HOME/qwen4-work/item286/fast_gate_tier1_*
exec bash $HOME/qwen4-work/item286/eval-146630.sh parity
