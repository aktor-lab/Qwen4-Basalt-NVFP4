#!/usr/bin/env bash
# Item #276 on omarchy-itxed (RTX PRO 4500, sm_120a): zero-code RC2 d3ddafb4 draft-width sweep.
# Phase 1 exact greedy parity (spec0 ref vs DF2 s8/s4/s3/s2 + MTP s8; c=1 + c=8) + fast_gate tier 1 per arm;
# phase 2 one server per arm A1(df2_s8) D(spec0) B4 B3 B2 C(mtp_s8) A2(df2_s8): speed_receipt --profile iterate
# prose/code/conv x c=1/8 separately; phase 3 aggregate.
# Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
set -euo pipefail
W=$HOME/item276
QB=./qwen4-basalt/qwen4-basalt
SRC=$QB/src-item256
BIN=/home/lasse/.cache/qwen4-cas/4e5d07d279ef23c2a8c079514bc0b25360e5ee708647a26203a26d5eb59d0223/basalt
PHASE=${1:-all}
test -x "$BIN"; echo "BIN=$BIN"; sha256sum "$BIN"
FG=$HOME/qwen4/tools/fast_gate.py
cd $W
if [[ $PHASE == all || $PHASE == parity ]]; then
  echo "=== Phase 1: exact greedy token-ID parity vs --spec 0 ==="
  set +e; python3 $W/item276_parity.py --bin "$BIN" --out-dir $W/parity > $W/parity.log 2>&1; prc=$?; set -e
  tail -8 $W/parity.log
  set +e
  for m in df2_s8 df2_s4 df2_s3 df2_s2 mtp_s8; do
    python3 $FG --candidate d3ddafb4-$m --track basalt --arch sm_120 --tier 1 --quality-mode exact --parity-first \
      --parity-cmd-spec0 "cat $W/parity/spec0_self_parity.json" --parity-cmd-spec8 "cat $W/parity/${m}_parity.json" \
      --out $W/fast_gate_tier1_$m.json > $W/fast_gate_tier1_$m.log 2>&1
    echo "TIER1 $m rc=$?"
  done
  set -e
  echo "PARITY_RC=$prc"
fi
if [[ $PHASE == all || $PHASE == perf ]]; then
  CAL=$W/cal_cache.json
  [[ -f $CAL ]] || cp $QB/item256/cal_cache.json $CAL
  echo "=== Phase 2: per-arm iterate sweeps (prose, code, conv; c=1,8) ==="
  i=0
  for m in df2_s8 spec0 df2_s4 df2_s3 df2_s2 mtp_s8 df2_s8; do
    i=$((i+1))
    python3 $W/item276_run_arm.py --out-dir $W/arms/${i}_$m --engine-bin "$BIN" --serve-dir $SRC --mode $m --cal-cache $CAL || echo "ARM ${i}_$m FAILED"
  done
  echo "=== Phase 3: aggregate ==="
  python3 $W/item276_aggregate.py $W
fi
echo EVAL_COMPLETE
