#!/usr/bin/env bash
# arm.sh <name> <A|B> <contexts> <concurrency> <max_context> <max_running> <reps>   (A = base 1a4c7f07, B = RC 4e74c440)
set -u
R=$HOME/qwen4/rc1-tier23; W=$HOME/qwen4/build/optbot84-rc1
DF=$HOME/qwen4-work/models/RadixArk--Qwen4-35B-A3B-Dflash2
name=$1; side=$2; ctxs=$3; conc=$4; maxctx=$5; maxrun=$6; reps=$7
if [ "$side" = A ]; then wt=$W/base; lab=basalt-1a4c7f07; else wt=$W/src; lab=basalt-4e74c440; fi
FLAGS="--kv int8 --suffix-draft 0 --spec 8 --dflash2 $DF --ple-io mapped --exp a3b_down_stream_min=65,df2_busy_slots=8,df2_busy_window=1,q80p_2048=1,df2_max_t=40"
mkdir -p $R/$name && cd $R/$name || exit 2
date -Is > started_at
$HOME/.venvs/sgbench/bin/python $HOME/qwen4-work/sm121-39/guard.py $name \
  $HOME/.venvs/sgbench/bin/python $R/run_arm.py --out-dir $R/$name --engine-bin $wt/bin/basalt --serve-dir $wt \
  --engine-label $lab --drafter-label dflash2 --contexts $ctxs --concurrency $conc --max-context $maxctx \
  --max-running $maxrun --reps $reps -- $FLAGS
rc=$?
echo $rc > rc; date -Is > finished_at
exit $rc
