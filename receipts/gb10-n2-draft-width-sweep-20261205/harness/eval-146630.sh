#!/usr/bin/env bash
# Item #286 on DGX Spark #2 (GB10 121 GiB, sm_121a): zero-code Unified RC2 6278d542 (CAS f9ed871f) draft-width sweep.
# Phase 1 exact greedy parity (spec0 ref vs DF2 s8/s4/s3/s2 + MTP s8; c=1 + c=4) + fast_gate tier 1 per arm;
# phase 2 one cold server per arm A1(df2_s8) D(spec0) B4 B3 B2 C(mtp_s8) A2(df2_s8): speed_receipt --profile iterate
# prose/code/conv x c=1/4 separately; phase 3 aggregate. All engines under memguard.sh 2.5 GiB / 4 s / 1.0 GiB.
# Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
set -euo pipefail
W=$HOME/qwen4-work/item286
BIN=$HOME/qwen4-cas/f9ed871f93ab4a319907612132646487811bea4bf60b4ba9667e36bd7beb8368/basalt
PY=$HOME/qwen4-work/item19/venv/bin/python
PHASE=${1:-all}
test -x "$BIN"; echo "BIN=$BIN"; sha256sum "$BIN" | tee $W/engine.sha256
git -C $HOME/qwen4-work/wt-item251-6278d542 rev-parse HEAD | tee $W/serve_head.txt
FG=$HOME/qwen4/tools/fast_gate.py
cd $W
nvidia-smi -q -d CLOCK,POWER > $W/stock-clocks-start.txt 2>&1 || true
if [[ $PHASE == all || $PHASE == parity ]]; then
  echo "=== Phase 1: exact greedy token-ID parity vs --spec 0 ==="
  set +e; $PY $W/parity-965720.py --bin "$BIN" --out-dir $W/parity > $W/parity.log 2>&1; prc=$?; set -e
  grep -E "vs spec0|OVERALL|FAILED" $W/parity.log || tail -5 $W/parity.log
  set +e
  for m in df2_s8 df2_s4 df2_s3 df2_s2 mtp_s8; do
    python3 $FG --candidate 6278d542-$m --track basalt --arch sm_121 --tier 1 --quality-mode exact --parity-first \
      --parity-cmd-spec0 "cat $W/parity/spec0_self_parity.json" --parity-cmd-spec8 "cat $W/parity/${m}_parity.json" \
      --out $W/fast_gate_tier1_$m.json > $W/fast_gate_tier1_$m.log 2>&1
    echo "TIER1 $m rc=$?"
  done
  set -e
  echo "PARITY_RC=$prc"
fi
if [[ $PHASE == all || $PHASE == perf ]]; then
  CAL=$W/cal_cache.json
  echo "=== Phase 2: per-arm iterate sweeps (prose, code, conv; c=1,4) ==="
  i=0
  for m in df2_s8 spec0 df2_s4 df2_s3 df2_s2 mtp_s8 df2_s8; do
    i=$((i+1))
    $PY $W/run_arm-5e6f6d.py --out-dir $W/arms/${i}_$m --engine-bin "$BIN" --mode $m --cal-cache $CAL || echo "ARM ${i}_$m FAILED"
  done
  echo "=== Phase 3: aggregate ==="
  python3 $W/aggregate-d9c09b.py $W
fi
nvidia-smi -q -d CLOCK,POWER > $W/stock-clocks-end.txt 2>&1 || true
echo EVAL_COMPLETE
