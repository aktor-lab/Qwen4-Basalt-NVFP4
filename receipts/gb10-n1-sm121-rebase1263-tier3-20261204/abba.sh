#!/usr/bin/env bash
R=$HOME/qwen4-work/runs/rebase-1263-tier3
DF=$HOME/qwen4-work/models/RadixArk--Qwen4-35B-A3B-Dflash2
A="--spec 8 --ple-io ram"
B="--spec 8 --dflash2 $DF --ple-io mapped --exp q80p_2048=1"
C="--spec 8 --dflash2 $DF --ple-io mapped --exp q80p_2048=1,df2_max_t=40"
run() { n=$1; s=$2; shift 2; echo "$(date -Is) start $n"; bash $R/arm.sh $n $s 8192 1,4,8 8848 8 3 "$@"; echo "$(date -Is) done $n rc=$?"; sleep 5; }
run A1_af7153c7 A $A
run B1_40b560297b B $B
run B2_40b560297b B $B
run A2_af7153c7 A $A
run C1_40b560297b_df2maxt40 B $C
run B3_40b560297b B $B
run C2_40b560297b_df2maxt40 B $C
echo "$(date -Is) ALLDONE"
