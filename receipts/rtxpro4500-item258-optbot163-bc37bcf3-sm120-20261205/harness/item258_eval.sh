#!/usr/bin/env bash
# Item #258 on omarchy-itxed (RTX PRO 4500, 82 SMs, sm_120a): Optbot #163 bc37bcf3 vs RC1 4e74c440, toolchain-matched.
# Phase ctest: GPU CTest both builds. Phase slots: greedy_identity --slots (solo vs batch) both arms, spec0 + DF2.
# Phase parity: exact B vs A spec0+spec8 c=1/2/4/8 + fast_gate tier 1. Phase abba: cold A1->B1->B2->A2 8K iterate
# (DF2 spec8 + plain spec0, c=1/2/4/8, --deterministic-parity), aggregate + fast_gate tier 2. Zero kernel edits.
# Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
set -uo pipefail
QB=./qwen4-basalt/qwen4-basalt
W=$QB/item258
H=$HOME/q4b-item258
PBIN=$(cat $W/bin-parent.txt); CBIN=$(cat $W/bin-cand.txt)
PHASES=${1:-ctest,slots,parity,abba}
export LD_LIBRARY_PATH=$QB/overlay/lib64 CUDA_VISIBLE_DEVICES=0 XDG_CACHE_HOME=$QB/cache CUDA_CACHE_PATH=$QB/cache/cuda
sha256sum "$PBIN" "$CBIN"
FG=$HOME/qwen4/tools/fast_gate.py
EXP="a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40"
CARD=(--kv int8 --ple-io direct --expert-cache 10240 --expert-profile $QB/qwen4exp-40x256.prof --resident-experts
      --ram-reserve-mib 4096 --vram-reserve-mib 1024 --pool-workers 4 --prefill-cpu-share 0 --checkpoint-pool-mib 0
      --suffix-draft 0 --eos-ids 2147483647 --exp $EXP)
has() { [[ ",$PHASES," == *",$1,"* ]]; }
if has ctest; then
  echo "=== ctest ==="
  for n in parent cand; do
    ctest --test-dir $H/build-$n -R 'mid_chain_parity|prompt_split_state_test|dec_gdn_parity|native_grouped_parity' \
      --output-on-failure --timeout 600 > $W/ctest-$n.log 2>&1
    echo "CTEST_$n rc=$?"; grep -E "tests passed|Passed|Failed|\*\*\*" $W/ctest-$n.log | tail -8
  done
fi
if has slots; then
  echo "=== greedy_identity --slots (shim: --batch 4 -> --max-running 4 for RC1 qwen4exp) ==="
  mkdir -p $W/slots
  for n in parent cand; do
    bin=$PBIN; [[ $n == cand ]] && bin=$CBIN
    for mode in spec0 spec8; do
      mf=(--spec 0); [[ $mode == spec8 ]] && mf=(--spec 8 --dflash2 $QB/dflash2)
      python3 $W/gi/greedy_identity.py --slots "$bin" --model $QB/Qwen4-35B-A3B-NVFP4.basalt --fixtures $H/src-cand/data/bench \
        --tokens 300 -- "${CARD[@]}" "${mf[@]}" > $W/slots/${n}_${mode}.log 2>&1
      echo "SLOTS_${n}_${mode} rc=$?"; tail -3 $W/slots/${n}_${mode}.log
    done
  done
fi
if has parity; then
  echo "=== exact greedy token-ID parity B(bc37bcf3) vs A(4e74c440), spec0+spec8, c=1/2/4/8 ==="
  python3 $W/item258_parity.py --parent-bin "$PBIN" --cand-bin "$CBIN" --src $H/src-cand --out-dir $W/parity > $W/parity.log 2>&1
  echo "PARITY_RC=$?"; tail -5 $W/parity.log
  python3 $FG --candidate bc37bcf3-optbot163 --track basalt --arch sm_120 --tier 1 --quality-mode exact --parity-first \
    --parity-cmd-spec0 "cat $W/parity/B_bc37bcf3_spec0_parity.json" --parity-cmd-spec8 "cat $W/parity/B_bc37bcf3_spec8_parity.json" \
    --out $W/fast_gate_tier1.json > $W/fast_gate_tier1.log 2>&1
  echo "TIER1 rc=$?"
fi
if has abba; then
  CAL=$W/cal_cache.json
  [[ -f $CAL ]] || cp $QB/item256/cal_cache.json $CAL
  echo "=== cold A1->B1->B2->A2 8K iterate, DF2 spec8 then plain spec0 ==="
  for spec in 8 0; do
    i=0
    for arm in A B B A; do
      i=$((i+1))
      bin=$PBIN; src=$H/src-parent; [[ $arm == B ]] && { bin=$CBIN; src=$H/src-cand; }
      python3 $W/item258_run_arm.py --out-dir $W/abba_s$spec/${i}_$arm --engine-bin "$bin" --serve-dir $src \
        --engine-label basalt-item258-$arm-s$spec --cal-cache $CAL --spec $spec --sweeps i8k
    done
  done
  for spec in 8 0; do python3 $W/item258_aggregate.py $W abba_s$spec; done
  c1=$(python3 -c 'import json;print(json.load(open("'$W'/perf_for_gate.json"))["base_8k_c1_tok_s"])')
  c8=$(python3 -c 'import json;print(json.load(open("'$W'/perf_for_gate.json"))["base_8k_c8_tok_s"])')
  python3 $FG --candidate bc37bcf3-optbot163 --track basalt --arch sm_120 --tier 2 --quality-mode exact --parity-first \
    --parity-cmd-spec0 "cat $W/parity/B_bc37bcf3_spec0_parity.json" --parity-cmd-spec8 "cat $W/parity/B_bc37bcf3_spec8_parity.json" \
    --perf-cmd "cat $W/perf_for_gate.json" --champion-c1 $c1 --champion-c8 $c8 --max-regression-pct 1.0 --timeout 120 \
    --out $W/fast_gate_tier2.json > $W/fast_gate_tier2.log 2>&1
  echo "TIER2 rc=$?"
fi
echo EVAL_COMPLETE
