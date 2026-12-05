#!/usr/bin/env bash
# arm.sh <name> <A|B> <dflash2|mtp>   (A = base 1a4c7f07, B = RC 4e74c440). 8K calibrated, c=1,4,8, 3 reps. No prefill sweeps.
set -u
R=$HOME/qwen4/rc1-tier23b; W=$HOME/qwen4/build/optbot84-rc1
DF=$HOME/qwen4-work/models/RadixArk--Qwen4-35B-A3B-Dflash2
name=$1; side=$2; dr=$3
if [ "$side" = A ]; then wt=$W/base; lab=basalt-1a4c7f07; else wt=$W/src; lab=basalt-4e74c440; fi
EXP="a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40"
if [ "$dr" = dflash2 ]; then DRAFT="--spec 8 --dflash2 $DF"; else DRAFT="--spec 8 --drafter mtp"; fi
FLAGS="--kv int8 --ple-io mapped --suffix-draft 0 $DRAFT --exp $EXP"
mkdir -p $R/$name && cd $R/$name || exit 2
sha256sum $wt/bin/basalt > engine.sha256
grep -E '^(Swap|MemAvail)' /proc/meminfo > meminfo_before; grep -E '^pswp' /proc/vmstat > vmstat_before
date -Is > started_at
$HOME/.venvs/sgbench/bin/python $HOME/qwen4-work/sm121-39/guard.py $name \
  $HOME/.venvs/sgbench/bin/python $R/run_arm.py --out-dir $R/$name --engine-bin $wt/bin/basalt --serve-dir $wt \
  --engine-label $lab --drafter-label $dr --contexts 8192 --concurrency 1,4,8 --max-context 8848 \
  --max-running 8 --reps 3 -- $FLAGS
rc=$?
echo $rc > rc; date -Is > finished_at
grep -E '^(Swap|MemAvail)' /proc/meminfo > meminfo_after; grep -E '^pswp' /proc/vmstat > vmstat_after
exit $rc
