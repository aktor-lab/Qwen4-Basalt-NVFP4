#!/bin/bash
# Item #263 system-a job 1: exact greedy parity (spec0 + spec8 DF2) via fast_gate Tier 1 --parity-first.
# Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai). Pre-built CAS binaries only; no builds.
set -euo pipefail
D=/home/lasse/qwen4-work/item263-df2-window-cap-736b4dec
H=$D/harness
cd $D
sha256sum -c binaries.sha256
nvidia-smi --query-gpu=name,driver_version,power.limit,power.default_limit,clocks.max.sm,persistence_mode --format=csv > $D/host_env.txt
set +e
python3 $H/fast_gate.py --candidate 736b4dec48bc79e4ab8f7af3b73dd498aadd1dc1-sm120-cap16 --track basalt --arch sm_120 --tier 1 \
  --quality-mode exact --parity-first \
  --parity-cmd-spec0 "python3 $H/parity_item263.py spec0" \
  --parity-cmd-spec8 "python3 $H/parity_item263.py spec8" \
  --timeout 3600 --out $D/parity/gate_pass.json
RC=$?; echo "TIER1_RC=$RC"
python3 - <<'PY'
import json
for m in ("spec0","spec8"):
    s=json.load(open(f"/home/lasse/qwen4-work/item263-df2-window-cap-736b4dec/parity/{m}-summary.json"))
    print(m, "passed", s["passed"])
    for k,v in s["comparisons"].items():
        print(" ", k, {w:f'{e["matched_tokens"]}/{e["total_tokens"]}' for w,e in v["by_width"].items()}, "mism", len(v["mismatches"]))
PY
exit $RC
