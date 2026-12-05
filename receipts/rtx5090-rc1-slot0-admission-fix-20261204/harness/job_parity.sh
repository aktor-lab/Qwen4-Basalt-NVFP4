#!/usr/bin/env bash
# Item #164 parity job (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai, equal collaborators)
set -uo pipefail
cd $HOME/qwen4-work/item164
(cd bins && sha256sum -c SHA256SUMS) || exit 3
python3 -u harness/parity.py 2>&1 | tee parity_run.log
echo "PARITY_RC=${PIPESTATUS[0]}"
