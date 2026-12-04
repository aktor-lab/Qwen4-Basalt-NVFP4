#!/bin/bash
# Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)
# Part 1: zero-compile df2_row_cost sweep on the installed champion 4849207c8c (bins/wave6full).
cd ~/qwen4-work/item4-screen; echo $$ > driver.pgid
B=bins/i4/champ; C=4849207c8c
./gate.sh rc-ctrlA1-policy0 $B $C "df2_max_t=8,df2_solo_policy=0"
for rc in 0.035 0.025 0.020 0.015; do
  ./gate.sh rc-$rc $B $C "df2_max_t=8,df2_solo_policy=1,df2_row_cost=$rc"
done
./gate.sh rc-ctrlA2-policy0 $B $C "df2_max_t=8,df2_solo_policy=0"
echo RCDONE
