#!/usr/bin/env bash
# arm.sh <name> <A|B> <df2|plain>: A = d77c9e3c4a (RC1 slot-0 fix), B = stacked RC 817913cb (4cec02b5 on d77c9e3c). Under guard.py (memguard 2.5 GiB / 4 s / 1.0 GiB hard).
set -u
R=$HOME/qwen4/rc187; W=$HOME/qwen4/build/rc187
DF=$HOME/qwen4-work/models/RadixArk--Qwen4-35B-A3B-Dflash2
name=$1; which=$2; mode=$3
. $W/cas_env
if [ $which = A ]; then BIN=$BIN_A; WT=$W/base; L=basalt-d77c9e3c; else BIN=$BIN_B; WT=$W/src; L=basalt-817913cb; fi
EXP="a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8"
if [ $mode = df2 ]; then FLAGS="--kv int8 --ple-io mapped --suffix-draft 0 --spec 8 --dflash2 $DF --exp $EXP"; DL=dflash2
else FLAGS="--kv int8 --ple-io mapped --suffix-draft 0 --spec 0 --exp $EXP"; DL=none; fi
mkdir -p $R/$name && cd $R/$name || exit 2
sha256sum $BIN > engine.sha256
grep -E '^(Swap|MemAvail)' /proc/meminfo > meminfo_before; date -Is > started_at
$HOME/.venvs/sgbench/bin/python $HOME/qwen4-work/sm121-39/guard.py $name \
  $HOME/.venvs/sgbench/bin/python $R/h/run_arm.py --out-dir $R/$name --engine-bin $BIN --serve-dir $WT \
  --engine-label $L --drafter-label $DL -- $FLAGS
rc=$?
echo $rc > rc; date -Is > finished_at; grep -E '^(Swap|MemAvail)' /proc/meminfo > meminfo_after
exit $rc
