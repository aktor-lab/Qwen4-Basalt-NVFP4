#!/usr/bin/env bash
# Item #278 GPU job on omarchy-itxed (RTX PRO 4500, 82 SMs, sm_120a), lease epoch 26: cea5baa9 vs RC2 6278d542.
# Phases: unit (ctest mid_chain/dense_tc/ple_win parity + drafter_default), diag (--diag-batch-check --max-running 8),
# parity (19-row exact greedy set incl. bgen8) + fast_gate tier 1, abba (cold A1->B1->B2->A2 iterate) + fast_gate tier 2.
# Zero source/kernel edits. Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
set -uo pipefail
QB=./qwen4-basalt/qwen4-basalt
H=$HOME/q4b-item278
W=$H/work
PBIN=$(cat $W/bin-parent.txt); CBIN=$(cat $W/bin-cand.txt)
PHASES=${1:-unit,diag,parity}
export LD_LIBRARY_PATH=$QB/overlay/lib64 CUDA_VISIBLE_DEVICES=0 XDG_CACHE_HOME=$H/xdg CUDA_CACHE_PATH=$QB/cache/cuda
sha256sum "$PBIN" "$CBIN"
FG=$HOME/qwen4/tools/fast_gate.py
PACK=$QB/Qwen4-35B-A3B-NVFP4.basalt
DIAG=(--model $PACK --max-running 8 --max-context 8848 --kv int8 --ple-io direct --expert-cache 10240
      --expert-profile $QB/qwen4exp-40x256.prof --resident-experts --ram-reserve-mib 4096 --vram-reserve-mib 1024
      --pool-workers 4 --prefill-cpu-share 0 --checkpoint-pool-mib 0 --prompt-cache 0 --suffix-draft 0)
has() { [[ ",$PHASES," == *",$1,"* ]]; }
cd $H
if has unit; then
  echo "=== unit: ctest kernel parity + drafter default ==="
  for n in parent cand; do
    ctest --test-dir $H/build-$n -R 'mid_chain_parity|dense_tc_parity|ple_win_parity|qwen4exp_drafter_default_test' \
      --output-on-failure --timeout 900 -V > $W/ctest-$n.log 2>&1
    echo "CTEST_$n rc=$?"; grep -E "tests passed|bitwise|PARITY|Passed|Failed|\*\*\*|all passed|differ" $W/ctest-$n.log | tail -14
  done
fi
if has diag; then
  echo "=== diag: --diag-batch-check --max-running 8 ==="
  mkdir -p $W/diag
  for leg in cand_noexp cand_exp parent_noexp; do
    bin=$CBIN; [[ $leg == parent* ]] && bin=$PBIN
    ex=(); [[ $leg == *_exp ]] && ex=(--exp a3b_down_stream_min=65,df2_max_t=8)
    timeout 1800 $bin --diag-batch-check --tokens-file $H/fixtures/struct.ids "${DIAG[@]}" "${ex[@]}" > $W/diag/$leg.log 2>&1
    echo "DIAG_$leg rc=$?"; grep -iE "windows compared|differ|PASSED|FAILED" $W/diag/$leg.log | tail -3
  done
fi
if has parity; then
  echo "=== parity: 19-row exact greedy set (solo + bgen4 + bgen8) ==="
  python3 $H/item278_parity.py --parent-bin "$PBIN" --cand-bin "$CBIN" --out $W/parity > $W/parity.log 2>&1
  echo "PARITY_RC=$?"; grep -vE "^\s*$" $W/parity.log | tail -16
  for g in B-df2-exp B-default-exp; do
    python3 $FG --candidate cea5baa9-$g --track basalt --arch sm_120 --tier 1 --quality-mode exact --parity-first \
      --parity-cmd-spec0 "cat $W/parity/gate_ref_spec0.json" --parity-cmd-spec8 "cat $W/parity/gate_$g.json" \
      --parent-binary $(dirname $PBIN) --candidate-binary $(dirname $CBIN) --cas-root $HOME/.cache/qwen4-cas \
      --out $W/fast_gate_tier1_$g.json > $W/fast_gate_tier1_$g.log 2>&1
    echo "TIER1 $g rc=$?"; tail -2 $W/fast_gate_tier1_$g.log
  done
fi
if has abba; then
  CAL=$W/cal_cache.json
  [[ -f $CAL ]] || cp $QB/item256/cal_cache.json $CAL
  echo "=== abba: cold A1->B1->B2->A2, DF2 default engine, prose/code/conv/structured x c=1,4,8 ==="
  i=0
  for arm in A B B A; do
    i=$((i+1))
    bin=$PBIN; src=$H/src-parent; lbl=basalt-6278d542-df2; [[ $arm == B ]] && { bin=$CBIN; src=$H/src-cand; lbl=basalt-cea5baa9-df2; }
    python3 $H/item278_run_arm.py --out-dir $W/abba/${i}_$arm --engine-bin "$bin" --serve-dir $src --mode df2 \
      --engine-label $lbl --cal-cache $CAL || echo "ARM ${i}_$arm FAILED"
  done
  python3 $H/item278_aggregate.py $W
  c1=$(python3 -c 'import json;print(json.load(open("'$W'/perf_for_gate.json"))["base_8k_c1_tok_s"])')
  c8=$(python3 -c 'import json;print(json.load(open("'$W'/perf_for_gate.json"))["base_8k_c8_tok_s"])')
  python3 $FG --candidate cea5baa9 --track basalt --arch sm_120 --tier 2 --quality-mode exact --parity-first \
    --parity-cmd-spec0 "cat $W/parity/gate_ref_spec0.json" --parity-cmd-spec8 "cat $W/parity/gate_B-df2-exp.json" \
    --perf-cmd "cat $W/perf_for_gate.json" --champion-c1 $c1 --champion-c8 $c8 --max-regression-pct 1.0 --timeout 120 \
    --parent-binary $(dirname $PBIN) --candidate-binary $(dirname $CBIN) --cas-root $HOME/.cache/qwen4-cas \
    --out $W/fast_gate_tier2.json > $W/fast_gate_tier2.log 2>&1
  echo "TIER2 rc=$?"; tail -3 $W/fast_gate_tier2.log
fi
if has abba_s0; then
  CAL=$W/cal_cache.json
  echo "=== abba_s0: cold A1->B1->B2->A2, --spec 0 (kernel-only), prose/code/conv/structured x c=1,4,8 ==="
  i=0
  for arm in A B B A; do
    i=$((i+1))
    bin=$PBIN; src=$H/src-parent; lbl=basalt-6278d542-s0; [[ $arm == B ]] && { bin=$CBIN; src=$H/src-cand; lbl=basalt-cea5baa9-s0; }
    python3 $H/item278_run_arm.py --out-dir $W/abba_s0/${i}_$arm --engine-bin "$bin" --serve-dir $src --mode spec0 \
      --engine-label $lbl --cal-cache $CAL || echo "ARM ${i}_$arm FAILED"
  done
  python3 $H/item278_aggregate.py $W abba_s0
fi
echo EVAL_COMPLETE
