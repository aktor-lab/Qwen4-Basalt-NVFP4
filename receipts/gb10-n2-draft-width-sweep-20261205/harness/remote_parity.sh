#!/usr/bin/env bash
# Internal run GPU job (DGX Spark #2, lease 25): parity re-run (engine flag fix) + tier-1 fast_gate per arm.
set -uo pipefail
cd $HOME/qwen4-work/run
rm -rf $HOME/qwen4-work/run/parity $HOME/qwen4-work/run/fast_gate_tier1_*
exec bash $HOME/qwen4-work/run/eval-146630.sh parity
