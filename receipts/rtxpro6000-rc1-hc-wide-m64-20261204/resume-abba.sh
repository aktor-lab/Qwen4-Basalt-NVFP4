#!/bin/bash
set -euo pipefail
test "${CUDA_DEVICE_ORDER}" = PCI_BUS_ID
test "${CUDA_VISIBLE_DEVICES}" = 0
export LD_LIBRARY_PATH=/usr/local/cuda/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}
candidate=$(cat candidate-bin)
python3 -c 'import json; d=json.load(open("parity/df2-wide-c16.json")); assert d["drafted_wide"] and d["equal"] == d["total"]'
for attempt in {1..120}; do
    status=0
    timeout --kill-after=10s 10800s python3 -u run_abba.py --candidate "$candidate" --calibrate-prompts | tee -a abba-progress.log || status=$?
    if [[ "$status" == 0 ]]; then
        timeout --kill-after=10s 600s python3 -u profile-wide.py "$candidate" | tee profile-progress.log
        exit 0
    fi
    if [[ "$status" != 75 ]]; then
        exit "$status"
    fi
    sleep 30
done
exit 75
