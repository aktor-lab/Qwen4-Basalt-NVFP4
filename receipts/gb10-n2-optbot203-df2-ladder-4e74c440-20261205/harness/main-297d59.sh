#!/usr/bin/env bash
# Item #209 (Optbot #203 T1) DGX Spark #2 sm_121a: parity -> fast_gate tier1 exact per arm -> ABBA ladder.
# Zero builds, zero code changes: single 4e74c440 CAS binary. Every engine wrapped in memguard.sh 2.5/4s/1.0.
# Equal collaborators: Lasse (Maxrio9 / @lasse_ai) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
set -uo pipefail
W=$HOME/qwen4-work/item209
BIN=$HOME/qwen4-cas/481a9b54e5c0b06df821571249537d6879f5d4437a2417e2234757c5c209082d/basalt
PY=$HOME/qwen4-work/item19/venv/bin/python
cd "$W"
echo "481a9b54e5c0b06df821571249537d6879f5d4437a2417e2234757c5c209082d  $BIN" | sha256sum -c - || exit 3
[ -f cal_cache.json ] || cp "$HOME/qwen4-work/item186/cal_cache.json" cal_cache.json

echo "=== PHASE 1: exact greedy parity (A/B1/B2/B3, c=4/8/16, spec0+spec8)"
python3 parity-0cd706.py --bin "$BIN" --out-dir "$W/parity" 2>&1 | tee parity.log
PRC=${PIPESTATUS[0]}

echo "=== PHASE 2: fast_gate tier1 --quality-mode exact per arm"
GATE_OK=1
for arm in B1 B2 B3; do
  python3 "$HOME/qwen4/tools/fast_gate.py" --candidate "4e74c440-$arm-item209" --track basalt --arch sm_121 --tier 1 \
    --parity-first --quality-mode exact \
    --parity-cmd-spec0 "cat $W/parity/${arm}_spec0_parity.json" \
    --parity-cmd-spec8 "cat $W/parity/${arm}_spec8_parity.json" \
    --out "$W/fast_gate_tier1_${arm}.json" > "$W/fast_gate_tier1_${arm}.stdout" 2>&1
  st=$(python3 -c "import json;print(json.load(open('$W/fast_gate_tier1_${arm}.json'))['status'])" 2>/dev/null || echo ERR)
  echo "GATE $arm $st"
  [ "$st" = PASS ] || GATE_OK=0
done
if [ "$PRC" != 0 ] || [ "$GATE_OK" != 1 ]; then
  echo "PARITY/GATE FAIL (prc=$PRC gate_ok=$GATE_OK); running ABBA anyway for diagnostics only"
fi

echo "=== PHASE 3: ABBA ladder A1 B1a B2a B3a B3b B2b B1b A2 (c=4,8 @8K + 256p/256o)"
for spec in A:A1 B1:B1a B2:B2a B3:B3a B3:B3b B2:B2b B1:B1b A:A2; do
  kind=${spec%%:*}; tag=${spec##*:}
  [ -f "$W/abba/$tag/mem_stats.json" ] && { echo "reuse $tag"; continue; }
  python3 run_arm-1596e6.py --out-dir "$W/abba/$tag" --engine-bin "$BIN" --engine-label "basalt-4e74c440-$kind" \
    --arm-kind "$kind" --cal-cache "$W/cal_cache.json" 2>&1 | tail -1
done
echo "=== DONE parity_rc=$PRC gate_ok=$GATE_OK"
