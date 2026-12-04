#!/usr/bin/env bash
# arm.sh <name> <A|B>   (A = RC1 4e74c440, B = candidate 849ba39e). DFlash2 card, 8K calibrated, c=1,8,16,32,64, decode-only. No prefill sweeps.
set -u
R=$HOME/qwen4/ob113
DF=$HOME/qwen4-work/models/RadixArk--Qwen4-35B-A3B-Dflash2
name=$1; side=$2
if [ "$side" = A ]; then wt=$HOME/qwen4/build/optbot84-rc1/src; lab=basalt-4e74c440; else wt=$HOME/qwen4/build/optbot113-rp/src; lab=basalt-849ba39e; fi
EXP="a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40"
FLAGS="--kv int8 --ple-io mapped --suffix-draft 0 --spec 8 --dflash2 $DF --exp $EXP"
mkdir -p $R/$name && cd $R/$name || exit 2
sha256sum $wt/bin/basalt > engine.sha256
grep -E '^(Swap|MemAvail)' /proc/meminfo > meminfo_before; grep -E '^pswp' /proc/vmstat > vmstat_before
date -Is > started_at
$HOME/.venvs/sgbench/bin/python $HOME/qwen4-work/sm121-39/guard.py $name \
  $HOME/.venvs/sgbench/bin/python $R/run_arm.py --out-dir $R/$name --engine-bin $wt/bin/basalt --serve-dir $wt \
  --engine-label $lab --drafter-label dflash2 --contexts 8192 --concurrency 1,8,16,32,64 --max-context 8848 \
  --max-running 64 --reps 1 -- $FLAGS
rc=$?
echo $rc > rc; date -Is > finished_at
grep -E '^(Swap|MemAvail)' /proc/meminfo > meminfo_after; grep -E '^pswp' /proc/vmstat > vmstat_after
exit $rc
