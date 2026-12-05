#!/usr/bin/env bash
# arm.sh <name> <A|B> <contexts> <concurrency> <max_context> <max_running> <reps> [extra server flags...]
set -u
R=<work>/qwen4-work/runs/rebase-1263-tier3
name=$1; side=$2; ctxs=$3; conc=$4; maxctx=$5; maxrun=$6; reps=$7; shift 7
if [ "$side" = A ]; then wt=<work>/qwen4-work/wt-rebase-1263-base-af7153c7; lab=basalt-af7153c7; dr=mtp
else wt=<work>/qwen4-work/wt-rebase-1263-40b560297b; lab=basalt-40b560297b; dr=dflash2; fi
mkdir -p $R/$name && cd $R/$name || exit 2
date -Is > started_at
$HOME/.venvs/sgbench/bin/python <work>/qwen4-work/sm121-39/guard.py $name \
  $HOME/.venvs/sgbench/bin/python $R/run_arm2.py --out-dir $R/$name --engine-bin $wt/bin/basalt --serve-dir $wt \
  --engine-label $lab --drafter-label $dr --contexts $ctxs --concurrency $conc --max-context $maxctx \
  --max-running $maxrun --reps $reps -- "$@"
rc=$?
echo $rc > rc; date -Is > finished_at
exit $rc
