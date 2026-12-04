#!/usr/bin/env bash
R=$HOME/qwen4-work/runs/rebase-1263-tier3
DF=$HOME/qwen4-work/models/RadixArk--Qwen4-35B-A3B-Dflash2
B="--spec 8 --dflash2 $DF --ple-io mapped --exp q80p_2048=1"
until grep -q ALLDONE $R/abba.log; do sleep 10; done
echo "$(date -Is) start parity"
mkdir -p $R/parity_df2maxt40 && cd $R/parity_df2maxt40 && cp $R/run_parity.py . && \
  $HOME/.venvs/sgbench/bin/python $HOME/qwen4-work/sm121-39/guard.py parity $HOME/.venvs/sgbench/bin/python run_parity.py > parity.log 2>&1
echo "$(date -Is) done parity rc=$?"; sleep 5
echo "$(date -Is) start S32K"; bash $R/arm2.sh S32K_40b560297b B 32768 1,4 34816 4 3 $B; echo "$(date -Is) done S32K rc=$?"; sleep 5
echo "$(date -Is) start S128K"; bash $R/arm2.sh S128K_40b560297b B 131072 1 135168 1 3 $B; echo "$(date -Is) done S128K rc=$?"
echo "$(date -Is) SCALEDONE"
