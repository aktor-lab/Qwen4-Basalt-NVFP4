#!/usr/bin/env bash
# arm.sh <name> <df2|plain> <sweeps> [extra-exp]: one fresh server on CAS 8925618a (RC 817913cb), under guard.py -> memguard.sh 2.5 GiB / 4 s / 1.0 GiB hard.
set -u
R=$HOME/qwen4/db228; W=$HOME/qwen4/build/rc187
DF=$HOME/qwen4-work/models/RadixArk--Qwen4-35B-A3B-Dflash2
BIN=$HOME/qwen4-cas/8925618a0d99a0c38676f55f5eac693ab25de3ba5259f0125ce93edcb841b54c/basalt
name=$1; mode=$2; sweeps=$3; xexp=${4:-df2_busy_slots=8}
EXP="a3b_down_stream_min=65,q80p_2048=1,$xexp"
if [ $mode = df2 ]; then FLAGS="--kv int8 --ple-io mapped --suffix-draft 0 --spec 8 --dflash2 $DF --exp $EXP"; DL=dflash2
else FLAGS="--kv int8 --ple-io mapped --suffix-draft 0 --spec 0 --exp $EXP"; DL=none; fi
mkdir -p $R/$name && cd $R/$name || exit 2
sha256sum $BIN > engine.sha256; echo "$EXP" > exp.txt
grep -E '^(Swap|MemAvail)' /proc/meminfo > meminfo_before; date -Is > started_at
$HOME/.venvs/sgbench/bin/python $HOME/qwen4-work/sm121-39/guard.py $name \
  $HOME/.venvs/sgbench/bin/python $R/h/run_arm.py --out-dir $R/$name --engine-bin $BIN --serve-dir $W/src \
  --engine-label basalt-817913cb --drafter-label $DL --sweeps $sweeps -- $FLAGS
rc=$?
echo $rc > rc; date -Is > finished_at; grep -E '^(Swap|MemAvail)' /proc/meminfo > meminfo_after
exit $rc
