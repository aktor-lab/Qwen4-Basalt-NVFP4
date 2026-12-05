#!/usr/bin/env bash
# Item #256 on RTX PRO 4500 box (RTX PRO 4500, sm_120a): zero-compile df2_c4_cap=16 runtime-flag screen on RC2 d3ddafb4.
# Same binary for both arms. Phase 1 exact parity (B vs A, spec0+spec8, c=1/2/4/8) + fast_gate tier 1;
# phase 2 cold A1->B1->B2->A2 DFlash2 spec8 (short DecodeBench-matched + 8K iterate, c=1/2/4/8); phase 3 aggregate + tier 2.
# Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
set -euo pipefail
QB=./qwen4-basalt/qwen4-basalt
W=$QB/item256
SRC=$QB/src-item256
BIN=$(cat $W/cas_bin.txt)
PHASE=${1:-all}
test -x "$BIN"; echo "BIN=$BIN"; sha256sum "$BIN"
FG=$HOME/qwen4/tools/fast_gate.py
if [[ $PHASE == all || $PHASE == parity ]]; then
  echo "=== Phase 1: exact greedy token-ID parity B(df2_c4_cap=16) vs A(default), spec0+spec8, c=1/2/4/8 ==="
  set +e; python3 $W/parity-0131fd.py --bin "$BIN" --out-dir $W/parity > $W/parity.log 2>&1; prc=$?; set -e
  tail -6 $W/parity.log
  set +e
  python3 $FG --candidate d3ddafb4-df2_c4_cap16 --track basalt --arch sm_120 --tier 1 --quality-mode exact --parity-first \
    --parity-cmd-spec0 "cat $W/parity/B_c4cap16_spec0_parity.json" --parity-cmd-spec8 "cat $W/parity/B_c4cap16_spec8_parity.json" \
    --out $W/fast_gate_tier1.json > $W/fast_gate_tier1.log 2>&1
  echo "TIER1 rc=$?"; set -e
  echo "PARITY_RC=$prc"
fi
if [[ $PHASE == all || $PHASE == abba ]]; then
  CAL=$W/cal_cache.json
  [[ -f $CAL ]] || cp $QB/item201/cal_cache.json $CAL
  echo "=== Phase 2: spec8 DFlash2 cold A1->B1->B2->A2 (short + i8k, c=1/2/4/8) ==="
  i=0
  for arm in A B B A; do
    i=$((i+1))
    x=""; [[ $arm == B ]] && x="df2_c4_cap=16"
    python3 $W/run_arm-7fa79b.py --out-dir $W/abba/${i}_$arm --engine-bin "$BIN" --serve-dir $SRC \
      --engine-label basalt-d3ddafb4-df2cap-$arm --cal-cache $CAL --arm-exp "$x" --spec 8 --sweeps short,i8k
  done
  echo "=== Phase 3: aggregate + fast_gate tier 2 ==="
  python3 $W/aggregate-f30bf9.py $W
  c1=$(python3 -c 'import json;print(json.load(open("'$W'/perf_for_gate.json"))["base_8k_c1_tok_s"])')
  c8=$(python3 -c 'import json;print(json.load(open("'$W'/perf_for_gate.json"))["base_8k_c8_tok_s"])')
  set +e
  python3 $FG --candidate d3ddafb4-df2_c4_cap16 --track basalt --arch sm_120 --tier 2 --quality-mode exact --parity-first \
    --parity-cmd-spec0 "cat $W/parity/B_c4cap16_spec0_parity.json" --parity-cmd-spec8 "cat $W/parity/B_c4cap16_spec8_parity.json" \
    --perf-cmd "cat $W/perf_for_gate.json" --champion-c1 $c1 --champion-c8 $c8 --max-regression-pct 1.0 --timeout 120 \
    --out $W/fast_gate_tier2.json > $W/fast_gate_tier2.log 2>&1
  echo "TIER2 rc=$?"; set -e
fi
echo EVAL_COMPLETE
