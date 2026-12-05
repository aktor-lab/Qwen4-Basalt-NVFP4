#!/usr/bin/env bash
# Item #164 same-toolchain cold ABBA decode sweep (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai, equal collaborators)
set -uo pipefail
cd $HOME/qwen4-work/item164
python3 -u harness/sweep_st.py 2>&1 | tee sweep_st_run.log
rc=${PIPESTATUS[0]}
python3 harness/agg_st.py . 2>&1 | tee agg_st.log
echo "SWEEP_RC=$rc"
