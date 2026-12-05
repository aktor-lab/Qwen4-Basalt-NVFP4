#!/usr/bin/env bash
# Item #292 (card 003-optbot201-cr1-smalln-gemv-gates-160sm-screen) on system-a (RTX 5090, 170 SMs), lease_epoch 52.
# CR-1 59d80849 per-lever exact iterate screen: Tier-1 parity -> per-lever ABBA (spec8, spec0) -> Tier-2 -> nsys proof.
# Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai). Zero builds; container-built CAS binaries.
set -euo pipefail
W=/home/lasse/qwen4-work/item292-cr1-160sm-59d80849
CAS=/home/lasse/.cache/qwen4-cas
PD=${PARENT_DIGEST:?}
CD=${CAND_DIGEST:?}
cd "$W"
mkdir -p parity speed nsys
TC=(--parent-binary "$CAS/$PD" --candidate-binary "$CAS/$CD" --cas-root "$CAS")
echo "=== [3/5] analysis ==="
python3 harness/analyze_item292.py > speed/analysis.json
python3 -c "
import json; a=json.load(open('speed/analysis.json'))
for k,v in a['gate'].items(): print(k, v['verdict'], 'violations', len(v['violations']), 'wins', len(v['wins']))"
echo "=== [4/5] fast_gate Tier-2 exact --parity-first per arm x mode (parity rows reused, perf from ABBA) ==="
for arm in B1 B2 B12; do
  for panel in spec0 spec8; do
    python3 harness/perf_for_gate_item292.py speed/analysis.json $arm $panel > speed/perf_for_gate_${arm}_${panel}.json
    C1=$(python3 -c "import json;print(json.load(open('speed/perf_for_gate_${arm}_${panel}.json'))['base_8k_c1_tok_s'])")
    C8=$(python3 -c "import json;print(json.load(open('speed/perf_for_gate_${arm}_${panel}.json'))['base_8k_c8_tok_s'])")
    set +e
    python3 harness/fast_gate.py --candidate 59d80849-cr1-$arm-$panel --track basalt --arch sm_120 --tier 2 --quality-mode exact --parity-first \
      --timeout 600 "${TC[@]}" --champion-c1 "$C1" --champion-c8 "$C8" --max-regression-pct 1.0 \
      --perf-cmd "cat $W/speed/perf_for_gate_${arm}_${panel}.json" \
      --parity-cmd-spec0 "cat $W/parity/${arm}_spec0_parity.json" --parity-cmd-spec8 "cat $W/parity/${arm}_spec8_parity.json" \
      --out parity/gate_tier2_${arm}_${panel}.json > parity/gate_tier2_${arm}_${panel}.log 2>&1
    set -e
    echo "tier2 $arm $panel $(python3 -c "import json;print(json.load(open('parity/gate_tier2_${arm}_${panel}.json'))['status'])" 2>/dev/null || echo MISSING)"
  done
done
echo "=== [5/5] nsys kernel-launch proof (A, B1, B2, B12 x spec0, spec8) ==="
set +e
python3 harness/nsys_item292.py > nsys/nsys.log 2>&1; echo "NSYS_RC=$?"
set -e
tail -30 nsys/nsys.log
echo ITEM292_DONE
