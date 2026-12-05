#!/usr/bin/env bash
# arm.sh <name> <A|B> <df2|plain>: A = RC1 4e74c440, B = Neon Strike #1 62efa29d. 8K calibrated, c=1,8, 3 reps, decode + E2E. No prefill sweeps.
set -u
R=$HOME/qwen4/ns62
DF=$HOME/qwen4-work/models/RadixArk--Qwen4-35B-A3B-Dflash2
name=$1; which=$2; mode=$3
if [ $which = A ]; then BIN=$HOME/qwen4-cas/481a9b54e5c0b06df821571249537d6879f5d4437a2417e2234757c5c209082d/basalt; WT=$HOME/qwen4/build/optbot84-rc1/src; L=basalt-4e74c440
else BIN=$HOME/qwen4-cas/af003978a01a1fc3d5daf22a1c66f97132ee5e47908a75bf6f15f4841096cfb0/basalt; WT=$HOME/qwen4/build/neon62-s1/src; L=basalt-62efa29d; fi
EXP="a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8"
if [ $mode = df2 ]; then FLAGS="--kv int8 --ple-io mapped --suffix-draft 0 --spec 8 --dflash2 $DF --exp $EXP"; DL=dflash2
else FLAGS="--kv int8 --ple-io mapped --suffix-draft 0 --spec 0 --exp $EXP"; DL=none; fi
mkdir -p $R/$name && cd $R/$name || exit 2
sha256sum $BIN > engine.sha256
grep -E '^(Swap|MemAvail)' /proc/meminfo > meminfo_before; grep -E '^pswp' /proc/vmstat > vmstat_before
date -Is > started_at
$HOME/.venvs/sgbench/bin/python $HOME/qwen4-work/sm121-39/guard.py $name \
  $HOME/.venvs/sgbench/bin/python $R/run_arm.py --out-dir $R/$name --engine-bin $BIN --serve-dir $WT \
  --engine-label $L --drafter-label $DL --contexts 8192 --concurrency 1,8 --max-context 8848 \
  --max-running 8 --reps 3 -- $FLAGS
rc=$?
echo $rc > rc; date -Is > finished_at
grep -E '^(Swap|MemAvail)' /proc/meminfo > meminfo_after; grep -E '^pswp' /proc/vmstat > vmstat_after
exit $rc
