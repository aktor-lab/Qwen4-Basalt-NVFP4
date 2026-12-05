#!/usr/bin/env bash
# Item #282 (card sm120-df2-c4-cap16-sm-gated-default-5090) on system-a, lease_epoch 51.
# Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai). Zero builds; Item #263 CAS binaries.
set -euo pipefail
W=/home/lasse/qwen4-work/item282-cap16-highc-736b4dec
CAS=/home/lasse/.cache/qwen4-cas
A=fbc8f92d0cf46e0af668d907bd7b0c99eba7a0d5e081ae82ac818ecc109032a7
B=5f16aa02d7f8a9334c37998a970e7ad9fee2fe9b3af6fe3e504efb6d44e6b2c2
cd "$W"
mkdir -p parity speed
[ -d fixtures ] || cp -r /home/lasse/qwen4-work/item263-df2-window-cap-736b4dec/fixtures fixtures
sha256sum "$CAS/$A/basalt" "$CAS/$B/basalt" | tee binaries.sha256
grep -q "^$A " binaries.sha256 && grep -q "^$B " binaries.sha256
nvidia-smi --query-gpu=name,driver_version,power.limit,power.default_limit,clocks.max.sm,persistence_mode --format=csv | tee host_env.txt
GATE_COMMON=(--candidate 736b4dec48bc79e4ab8f7af3b73dd498aadd1dc1-sm120-cap16-highc --track basalt --arch sm_120
  --quality-mode exact --parity-first --timeout 3000
  --parity-cmd-spec0 "python3 $W/harness/parity_item282.py spec0"
  --parity-cmd-spec8 "python3 $W/harness/parity_item282.py spec8"
  --parent-binary "$CAS/$A" --candidate-binary "$CAS/$B" --cas-root "$CAS")
echo "=== [1/4] fast_gate Tier-1 exact parity (spec0 + DF2, w16/w32) ==="
python3 harness/fast_gate.py "${GATE_COMMON[@]}" --tier 1 --out parity/gate_pass.json
python3 -c "import json,sys; s=json.load(open('parity/gate_pass.json'))['status']; print('tier1', s); sys.exit(0 if s=='PASS' else 3)"
echo "=== [2/4] ABBA A1->B1->B2->A2, DF2 c=4,8,16,32,64 x prose,code,conv,structured ==="
python3 harness/abba_item282.py
echo "=== [3/4] analysis ==="
python3 harness/analyze_item282.py > speed/analysis.json
python3 harness/perf_for_gate_item282.py speed/analysis.json > speed/perf_for_gate.json
cat speed/perf_for_gate.json
C1=$(python3 -c "import json;print(json.load(open('speed/perf_for_gate.json'))['base_8k_c1_tok_s'])")
C8=$(python3 -c "import json;print(json.load(open('speed/perf_for_gate.json'))['base_8k_c8_tok_s'])")
echo "=== [4/4] fast_gate Tier-2 parity-first (parity rows reused) + high-c perf ==="
python3 harness/fast_gate.py "${GATE_COMMON[@]}" --tier 2 --champion-c1 "$C1" --champion-c8 "$C8" \
  --max-regression-pct 1.0 --perf-cmd "cat $W/speed/perf_for_gate.json" --out parity/gate_tier2.json || true
python3 -c "
import json
g=json.load(open('parity/gate_tier2.json')); a=json.load(open('speed/analysis.json'))
print('tier2', g['status'], 'per-workload gate', a['gate']['verdict'], a['gate']['violations'])"
echo ITEM282_DONE
