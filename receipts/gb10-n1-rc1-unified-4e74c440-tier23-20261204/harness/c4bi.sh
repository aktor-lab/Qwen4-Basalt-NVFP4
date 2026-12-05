#!/usr/bin/env bash
# Internal run c=4 batched oracle via the engine's own tools/batch_identity.py (works on both binaries; base 1a4c7f07 lacks the
# RC's keyword-BGEN parity path). Same tool copy (base tree) for both sides. 4 slots, 512 tokens, card flags, no --deterministic-parity (base 1a4c7f07 refuses BGEN under it), matching internal run bi runs.
set -u
O=$HOME/qwen4/rc1-tier23b/c4bi; mkdir -p $O; cd $O
W=$HOME/qwen4/build/optbot84-rc1; PY=$HOME/.venvs/sgbench/bin/python; T=$W/base/tools/batch_identity.py
M=$HOME/qwen4-work/models/Qwen4-35B-A3B-NVFP4.basalt; DF=$HOME/qwen4-work/models/RadixArk--Qwen4-35B-A3B-Dflash2
PROF=$HOME/qwen4-work/sm121-39/pinned/data/profiles/qwen4exp-40x256.prof
COMMON="--max-context 8192 --kv int8 --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --ple-io mapped --exp a3b_down_stream_min=65,df2_busy_slots=8,df2_busy_window=1,q80p_2048=1 --expert-profile $PROF --expert-cache 10240"
for arm in spec0 dflash2 mtp; do
  case $arm in spec0) D="--spec 0";; dflash2) D="--spec 8 --dflash2 $DF";; mtp) D="--spec 8 --drafter mtp";; esac
  for side in base src; do
    for i in $(seq 60); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 2; done
    n=${side}_${arm}; mkdir -p $n
    $PY $T $W/$side/bin/basalt --model $M --slots 4 --tokens 512 --fixtures $HOME/qwen4/rc1-tier1/fixtures \
      --out $n/report.json --log-dir $n -- $COMMON $D > $n.log 2>&1
    echo "$n rc=$? $(tail -2 $n.log | tr '\n' ' ')"
  done
done
echo C4BIDONE
