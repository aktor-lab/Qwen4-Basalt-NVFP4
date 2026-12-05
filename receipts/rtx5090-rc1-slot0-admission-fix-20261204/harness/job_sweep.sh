#!/usr/bin/env bash
# Internal run cold A/B/A decode sweep (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai, equal collaborators)
set -uo pipefail
cd <work>/qwen4-work/run
python3 -u harness/sweep.py 2>&1 | tee sweep_run.log
rc=${PIPESTATUS[0]}
python3 harness/agg.py . 2>&1 | tee agg.log
echo "SWEEP_RC=$rc"
