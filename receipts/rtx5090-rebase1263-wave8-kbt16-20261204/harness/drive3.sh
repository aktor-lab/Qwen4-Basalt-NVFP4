#!/bin/bash
# Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)
# Internal run phase 3: third repeat of every Arm C cell (interleaved), plus the champion with q80p_2048=1 so the flag
# can be separated from the commit.
. <work>/qwen4-work/screen/lib_i26.sh; echo $$ > driver.pgid
perf C-t40-r3 $C $CSRC "df2_max_t=40,$X"
perf P-t40-r3 $P $PSRC "df2_max_t=40,$X"
perf P-t40-q80p-r1 $P $PSRC "df2_max_t=40,$X,q80p_2048=1"
perf C-t40-q80p-r3 $C $CSRC "df2_max_t=40,$X,q80p_2048=1"
perf P-t40-q80p-r2 $P $PSRC "df2_max_t=40,$X,q80p_2048=1"
perf P-t8-r3 $P $PSRC "df2_max_t=8,$X"
perf C-t8-r3 $C $CSRC "df2_max_t=8,$X"
python3 summ_i26.py
echo PHASE3DONE
