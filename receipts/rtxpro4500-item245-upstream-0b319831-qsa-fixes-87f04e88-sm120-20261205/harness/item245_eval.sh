#!/usr/bin/env bash
# Item #245 omarchy-itxed (RTX PRO 4500, sm_120a): Tier-1/2 exact parity + cold A'->B->B->A' ABBA for 87f04e88 vs 20031013.
# Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
set -euo pipefail
QB=./qwen4-basalt/qwen4-basalt
W=$QB/item245
CAS=$HOME/.cache/qwen4-cas
CAND_BIN=$CAS/33f5f8bf50d6412b3fa4cb7667e1db90fc3dabd5c628f6f82b21a1754704332d/basalt
XPARENT_BIN=$CAS/0b47770d370fd64ca0b50e5d97fddecaaa4daa974c14925e2d3f1b1b5bbe51a7/basalt
PARENT_BIN=$CAS/$(cat $W/digest_parent.txt)/basalt
SRC_CAND=$QB/src-item214
SRC_PARENT=$QB/src-item245-parent
PHASE=${1:-all}
test -x "$CAND_BIN"; test -x "$PARENT_BIN"; test -x "$XPARENT_BIN"
echo "PARENT_BIN=$PARENT_BIN CAND_BIN=$CAND_BIN XPARENT_BIN=$XPARENT_BIN"

if [[ $PHASE == all || $PHASE == parity ]]; then
  echo "=== Phase 1: exact greedy token-ID parity (c=1,4,8; spec_0 & spec_8 DFlash2) ==="
  set +e
  python3 $W/item245_parity.py --parent-bin "$PARENT_BIN" --cand-bin "$CAND_BIN" --xparent-bin "$XPARENT_BIN" --out-dir $W/parity > $W/parity.log 2>&1
  prc=$?
  set -e
  tail -5 $W/parity.log
  echo "=== Phase 2: fast_gate --tier 1 ==="
  set +e
  python3 $HOME/qwen4/tools/fast_gate.py --candidate 87f04e88-upstream-0b319831-qsa-fixes-sm120 --track basalt --arch sm_120 \
    --tier 1 --quality-mode exact --parity-first \
    --parity-cmd-spec0 "cat $W/parity/spec0_parity.json" --parity-cmd-spec8 "cat $W/parity/spec8_parity.json" \
    --out $W/fast_gate_tier1.json > $W/fast_gate_tier1.log 2>&1
  frc=$?
  set -e
  tail -3 $W/fast_gate_tier1.log
  if [[ $prc -ne 0 || $frc -ne 0 ]]; then echo "PARITY_FAIL prc=$prc frc=$frc"; exit 3; fi
  echo PARITY_PASS
fi

if [[ $PHASE == all || $PHASE == abba ]]; then
  echo "=== Phase 3: cold ABBA A1'->B1->B2->A2' ==="
  CAL=$W/cal_cache.json
  python3 $W/item245_run_arm.py --out-dir $W/abba/A1_parent_20031013 --engine-bin "$PARENT_BIN" --serve-dir $SRC_PARENT --engine-label basalt-20031013-parent-tc134 --cal-cache $CAL
  python3 $W/item245_run_arm.py --out-dir $W/abba/B1_cand_87f04e88 --engine-bin "$CAND_BIN" --serve-dir $SRC_CAND --engine-label basalt-87f04e88-cand --cal-cache $CAL
  python3 $W/item245_run_arm.py --out-dir $W/abba/B2_cand_87f04e88 --engine-bin "$CAND_BIN" --serve-dir $SRC_CAND --engine-label basalt-87f04e88-cand --cal-cache $CAL
  python3 $W/item245_run_arm.py --out-dir $W/abba/A2_parent_20031013 --engine-bin "$PARENT_BIN" --serve-dir $SRC_PARENT --engine-label basalt-20031013-parent-tc134 --cal-cache $CAL
  echo "=== Phase 4: aggregate + fast_gate --tier 2 ==="
  python3 $W/item245_aggregate.py $W
  python3 $HOME/qwen4/tools/fast_gate.py --candidate 87f04e88-upstream-0b319831-qsa-fixes-sm120 --track basalt --arch sm_120 \
    --tier 2 --quality-mode exact --parity-first \
    --champion-c1 "$(python3 -c "import json;print(json.load(open('$W/perf_for_gate.json'))['base_8k_c1_tok_s'])")" \
    --champion-c8 "$(python3 -c "import json;print(json.load(open('$W/perf_for_gate.json'))['base_8k_c8_tok_s'])")" \
    --max-regression-pct 2.0 \
    --parity-cmd-spec0 "cat $W/parity/spec0_parity.json" --parity-cmd-spec8 "cat $W/parity/spec8_parity.json" \
    --perf-cmd "cat $W/perf_for_gate.json" --out $W/gate_pass.json > $W/fast_gate_tier2.log 2>&1 || echo "TIER2_GATE_RC=$?"
  tail -3 $W/fast_gate_tier2.log
fi
echo EVAL_COMPLETE
