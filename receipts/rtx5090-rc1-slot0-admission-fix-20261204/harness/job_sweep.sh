#!/usr/bin/env bash
# Item #164 cold A/B/A decode sweep (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai, equal collaborators)
set -uo pipefail
cd $HOME/qwen4-work/item164
python3 -u harness/sweep.py 2>&1 | tee sweep_run.log
rc=${PIPESTATUS[0]}
python3 harness/agg.py . 2>&1 | tee agg.log
echo "SWEEP_RC=$rc"
