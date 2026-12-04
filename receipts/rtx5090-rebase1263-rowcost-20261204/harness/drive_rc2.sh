#!/bin/bash
# extra c=1-only points above the default row cost (is there an optimum between 0.035 and the policy-0 rule?)
cd ~/qwen4-work/item4-screen; B=bins/i4/champ
for rc in 0.050 0.080; do
  CONC=1 ./perf_i4.sh i4-rc-$rc-c1only $B 8 "df2_max_t=8,df2_solo_policy=1,df2_row_cost=$rc" direct int8
done
echo RC2DONE
