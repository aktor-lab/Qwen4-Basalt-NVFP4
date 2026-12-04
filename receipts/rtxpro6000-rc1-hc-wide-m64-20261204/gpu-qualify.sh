#!/bin/bash
set -euo pipefail
test "${CUDA_DEVICE_ORDER}" = PCI_BUS_ID
test "${CUDA_VISIBLE_DEVICES}" = 0
export LD_LIBRARY_PATH=/usr/local/cuda/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}
candidate=$(cat candidate-bin)
timeout --kill-after=10s 600s python3 -u parity_df2_wide.py "$candidate" | tee parity-df2-wide-progress.log
timeout --kill-after=10s 10800s python3 -u run_abba.py --candidate "$candidate" --calibrate-prompts | tee abba-progress.log
timeout --kill-after=10s 600s python3 -u profile-wide.py "$candidate" | tee profile-progress.log
