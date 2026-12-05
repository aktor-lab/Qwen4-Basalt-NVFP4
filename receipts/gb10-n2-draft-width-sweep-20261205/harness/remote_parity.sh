#!/usr/bin/env bash
# Internal run GPU job (DGX Spark #2, lease 25): parity re-run (engine flag fix) + tier-1 fast_gate per arm.
set -uo pipefail
cd <work>/qwen4-work/run
rm -rf <work>/qwen4-work/run/parity <work>/qwen4-work/run/fast_gate_tier1_*
exec bash <work>/qwen4-work/run/eval-146630.sh parity
