#!/usr/bin/env bash
# Item #286 GPU job (DGX Spark #2, lease 25): same parity fixtures on cea5baa9 (CAS c891d264, includes d72817f5 reduction-order fix).
set -uo pipefail
W=$HOME/qwen4-work/item286
cd $W; rm -rf $W/parity_cea5baa9
$HOME/qwen4-work/item19/venv/bin/python $W/parity-965720.py --bin $HOME/qwen4-cas/c891d264a27ab19a57ef451edd23341827ecb7f21333f5dcb55ad239adcb77c4/basalt --out-dir $W/parity_cea5baa9 > $W/parity_cea5baa9.log 2>&1
echo "rc=$?"; grep -E "vs spec0|OVERALL|FAILED" $W/parity_cea5baa9.log
