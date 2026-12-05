#!/bin/bash
# Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)
# Internal run phase 2: warmed 8K throughput, one server session per arm, bracketed by the same-session champion 40b560297b.
. <work>/qwen4-work/screen/lib_i8.sh; echo $$ > driver.pgid
X="df2_solo_policy=0"
perf P-ctrl1-t8 $P $PSRC "df2_max_t=8,$X"
perf c2wd-A-t8 $C $CSRC "df2_max_t=8,$X"
perf c2wd-B-while8-gather-mapped $C $CSRC "df2_max_t=8,$X,df2_while_rounds=8,ple_gpu_gather=1" mapped
perf c2wd-B-while8-gather-direct $C $CSRC "df2_max_t=8,$X,df2_while_rounds=8,ple_gpu_gather=1" direct
perf c2wd-D-adaptive-t40 $C $CSRC "df2_max_t=40,$X,df2_adaptive=1,df2_row_budget=32,df2_busy_slots=24,df2_busy_window=2"
perf P-ctrl1-t40 $P $PSRC "df2_max_t=40,$X"
perf c2wd-A-t40 $C $CSRC "df2_max_t=40,$X"
CONC=1 perf c2wd-C-tree12 $C $CSRC "df2_max_t=8,$X,df2_tree_nodes=12,df2_tree_min_p=0.04"
perf P-ctrl2-t8 $P $PSRC "df2_max_t=8,$X"
python3 summ_i8.py
echo PHASE2DONE
