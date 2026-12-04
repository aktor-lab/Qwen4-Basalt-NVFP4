#!/bin/bash
set -euo pipefail
test "${CUDA_DEVICE_ORDER}" = PCI_BUS_ID
test "${CUDA_VISIBLE_DEVICES}" = 0
test -z "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits)"
export LD_LIBRARY_PATH=/usr/local/cuda/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}
timeout --kill-after=10s 120s ./hc-wide-test --a3b >wide-test.log 2>&1
tail -12 wide-test.log
timeout --kill-after=10s 120s ./build/hc_fused_parity --a3b 20 1 8 --check-only --stress 200 >narrow-test.log 2>&1
tail -12 narrow-test.log
timeout --kill-after=10s 1200s python3 -u parity.py "$(cat candidate-bin)" | tee parity-progress.log
