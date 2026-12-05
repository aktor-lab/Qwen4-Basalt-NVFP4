#!/bin/bash
# Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)
# Internal run phase 2 (Arm C): Tier-2 A/B speed, speed_receipt.py --calibrate-prompts, 8K, c=1,4,8, 3 workloads x 3 reps x 400 tok.
# Control P = 40b560297b, candidate C = 6bd4e41480; interleaved P/C/C/P so drift cancels; every arm twice.
. <work>/qwen4-work/screen/lib_i26.sh; echo $$ > driver.pgid
perf P-t8-r1 $P $PSRC "df2_max_t=8,$X"
perf C-t8-r1 $C $CSRC "df2_max_t=8,$X"
perf C-t40-r1 $C $CSRC "df2_max_t=40,$X"
perf P-t40-r1 $P $PSRC "df2_max_t=40,$X"
perf C-t40-q80p-r1 $C $CSRC "df2_max_t=40,$X,q80p_2048=1"
perf P-t40-r2 $P $PSRC "df2_max_t=40,$X"
perf C-t40-r2 $C $CSRC "df2_max_t=40,$X"
perf C-t40-q80p-r2 $C $CSRC "df2_max_t=40,$X,q80p_2048=1"
perf C-t8-r2 $C $CSRC "df2_max_t=8,$X"
perf P-t8-r2 $P $PSRC "df2_max_t=8,$X"
python3 summ_i26.py
echo PHASE2DONE
