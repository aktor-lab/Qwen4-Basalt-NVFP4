#!/usr/bin/env bash
# Item #247 / Item201 CR-1 on RTX PRO 4500 box (RTX PRO 4500, sm_120a): single-binary exact parity + per-lever ABBA, 59d80849.
# Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
set -euo pipefail
QB=./qwen4-basalt/qwen4-basalt
W=$QB/item201
SRC=$QB/src-item201
BIN=$(cat $W/cand_bin.txt)
PHASE=${1:-all}
test -x "$BIN"; echo "BIN=$BIN"
declare -A EXP=([A]="dense_tc_one_splitk=0,gates_wide_grid=0" [B1]="dense_tc_one_splitk=1,gates_wide_grid=0" [B2]="dense_tc_one_splitk=0,gates_wide_grid=1" [B12]="dense_tc_one_splitk=1,gates_wide_grid=1")
FG=$HOME/qwen4/tools/fast_gate.py
if [[ $PHASE == all || $PHASE == parity ]]; then
  echo "=== Phase 1: exact greedy token-ID parity, 4 arms x (spec0, spec8) x c=1/4/8 ==="
  set +e; python3 $W/parity-b6f86b.py --bin "$BIN" --out-dir $W/parity > $W/parity.log 2>&1; prc=$?; set -e
  tail -6 $W/parity.log
  echo "=== Phase 2: fast_gate --tier 1 per arm ==="
  for arm in B1_dense_tc_one B2_gates_wide B12_combined; do
    set +e
    python3 $FG --candidate 59d80849-cr1-$arm --track basalt --arch sm_120 --tier 1 --quality-mode exact --parity-first \
      --parity-cmd-spec0 "cat $W/parity/${arm}_spec0_parity.json" --parity-cmd-spec8 "cat $W/parity/${arm}_spec8_parity.json" \
      --out $W/fast_gate_tier1_$arm.json > $W/fast_gate_tier1_$arm.log 2>&1
    echo "TIER1 $arm rc=$?"; set -e
  done
  echo "PARITY_RC=$prc"
fi
if [[ $PHASE == all || $PHASE == abba ]]; then
  CAL=$W/cal_cache.json
  [[ -f $CAL ]] || cp $QB/item245/cal_cache.json $CAL
  for mode in 8 0; do
    echo "=== Phase 3: spec$mode per-lever ABBA A1->B1->B2->B12->B12->B2->B1->A2 ==="
    i=0
    for arm in A B1 B2 B12 B12 B2 B1 A; do
      i=$((i+1))
      python3 $W/run_arm-49fb35.py --out-dir $W/abba/spec$mode/${i}_$arm --engine-bin "$BIN" --serve-dir $SRC \
        --engine-label basalt-59d80849-cr1-$arm-spec$mode --cal-cache $CAL --arm-exp "${EXP[$arm]}" --spec $mode
    done
  done
  echo "=== Phase 4: aggregate ==="
  python3 $W/aggregate-2050e9.py $W
fi
echo EVAL_COMPLETE
