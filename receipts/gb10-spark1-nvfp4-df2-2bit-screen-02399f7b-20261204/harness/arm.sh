#!/usr/bin/env bash
# arm.sh <name> <screen 0|1>: 02399f7b binary, DFlash2 card, 8K calibrated, c=1,4,8, 3 reps, decode-only. No prefill sweeps.
set -u
R=$HOME/qwen4/ob159
DF=$HOME/qwen4-work/models/RadixArk--Qwen4-35B-A3B-Dflash2
BIN=$HOME/qwen4-cas/dd5b2c91ca90fcafc70e72210e30b35aecafb6a9f825123f45f533dc91325ae8/basalt
WT=$HOME/qwen4/build/optbot159-df2s/src
name=$1; scr=$2
EXP="a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_nvfp4_head_screen=$scr"
FLAGS="--kv int8 --ple-io mapped --suffix-draft 0 --spec 8 --dflash2 $DF --exp $EXP"
mkdir -p $R/$name && cd $R/$name || exit 2
sha256sum $BIN > engine.sha256
grep -E '^(Swap|MemAvail)' /proc/meminfo > meminfo_before; grep -E '^pswp' /proc/vmstat > vmstat_before
date -Is > started_at
$HOME/.venvs/sgbench/bin/python $HOME/qwen4-work/sm121-39/guard.py $name \
  $HOME/.venvs/sgbench/bin/python $R/run_arm.py --out-dir $R/$name --engine-bin $BIN --serve-dir $WT \
  --engine-label basalt-02399f7b-screen$scr --drafter-label dflash2 --contexts 8192 --concurrency 1,4,8 --max-context 8848 \
  --max-running 8 --reps 3 -- $FLAGS
rc=$?
echo $rc > rc; date -Is > finished_at
grep -E '^(Swap|MemAvail)' /proc/meminfo > meminfo_after; grep -E '^pswp' /proc/vmstat > vmstat_after
exit $rc
