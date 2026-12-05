#!/usr/bin/env bash
# arm.sh <name> <A|B> <dflash2|plain>   A = base 4e74c440, B = cand 4cec02b5 (both built on DGX Spark #4, sm_121a).
set -u
I=$HOME/item153; R=$I/abba; DF=$HOME/models/RadixArk--Qwen4-35B-A3B-Dflash2
name=$1; side=$2; dr=$3
if [ "$side" = A ]; then wt=$I/base; bin=$I/bin/base/basalt; lab=basalt-4e74c440; else wt=$I/src; bin=$I/bin/src/basalt; lab=basalt-4cec02b5; fi
EXP="a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40"
if [ "$dr" = dflash2 ]; then DRAFT="--spec 8 --dflash2 $DF"; else DRAFT="--spec 0"; fi
FLAGS="--kv int8 --ple-io mapped --suffix-draft 0 $DRAFT --exp $EXP"
mkdir -p $R/$name && cd $R/$name || exit 2
sha256sum $bin > engine.sha256
nvidia-smi --query-compute-apps=pid --format=csv,noheader > gpu_apps_before
[ -s gpu_apps_before ] && { echo "GPU busy" > error.txt; exit 3; }
grep -E '^(Swap|MemAvail)' /proc/meminfo > meminfo_before; date -Is > started_at
bash $I/h/guarded.sh $name $I/venv/bin/python $I/h/run_arm.py --out-dir $R/$name --engine-bin $bin --serve-dir $wt \
  --engine-label $lab --drafter-label $dr -- $FLAGS
rc=$?
echo $rc > rc; date -Is > finished_at; grep -E '^(Swap|MemAvail)' /proc/meminfo > meminfo_after
cp $I/guard/$name.guard.log . 2>/dev/null
exit $rc
