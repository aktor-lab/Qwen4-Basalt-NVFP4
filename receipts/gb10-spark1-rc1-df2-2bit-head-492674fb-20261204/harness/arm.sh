#!/usr/bin/env bash
# arm.sh <name> <A|B>   (A = RC1 4e74c440, B = candidate 492674fb). DFlash2 card, 8K calibrated, c=1,4,8, 3 reps, decode-only. No prefill sweeps.
set -u
R=$HOME/qwen4/ob143
DF=$HOME/qwen4-work/models/RadixArk--Qwen4-35B-A3B-Dflash2
name=$1; side=$2
if [ "$side" = A ]; then bin=$HOME/qwen4-cas/481a9b54e5c0b06df821571249537d6879f5d4437a2417e2234757c5c209082d/basalt; wt=$HOME/qwen4/build/optbot84-rc1/src; lab=basalt-4e74c440
else bin=$HOME/qwen4-cas/48b4e5c1ed6ebb2b60c59e2c101f6cb247f89dc202d1b0ed1d6a75dd3ed1991e/basalt; wt=$HOME/qwen4/build/optbot143-df2/src; lab=basalt-492674fb; fi
EXP="a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8"
FLAGS="--kv int8 --ple-io mapped --suffix-draft 0 --spec 8 --dflash2 $DF --exp $EXP"
mkdir -p $R/$name && cd $R/$name || exit 2
sha256sum $bin > engine.sha256
grep -E '^(Swap|MemAvail)' /proc/meminfo > meminfo_before; grep -E '^pswp' /proc/vmstat > vmstat_before
date -Is > started_at
$HOME/.venvs/sgbench/bin/python $HOME/qwen4-work/sm121-39/guard.py $name \
  $HOME/.venvs/sgbench/bin/python $R/run_arm.py --out-dir $R/$name --engine-bin $bin --serve-dir $wt \
  --engine-label $lab --drafter-label dflash2 --contexts 8192 --concurrency 1,4,8 --max-context 8848 \
  --max-running 8 --reps 3 -- $FLAGS
rc=$?
echo $rc > rc; date -Is > finished_at
grep -E '^(Swap|MemAvail)' /proc/meminfo > meminfo_after; grep -E '^pswp' /proc/vmstat > vmstat_after
exit $rc
