#!/bin/bash
# Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)
# Internal run phase 3: --ple-io ram WHILE arm, ple-io controls with the new flags off, WHILE-only / gather-only split,
# the DDTree one-line-fix diagnostic binary (not the gated artifact), repeats, closing champion controls.
. <work>/qwen4-work/screen/lib_i8.sh
until grep -q PHASE2DONE drv2.log; do sleep 5; done
echo $$ > driver.pgid
X="df2_solo_policy=0"; W="df2_while_rounds=8,ple_gpu_gather=1"; T="df2_tree_nodes=12,df2_tree_min_p=0.04"
F=bins/i8/c2wd-treefix
chmod +x parent.native_grouped_parity; timeout 300 ./parent.native_grouped_parity > gates/parent-40b56.native_grouped_parity.log 2>&1; echo "KTEST parent native_grouped_parity rc=$?"
par c2wd-B-while8-gather $C 8 8 "$X,$W" ram
par c2wd-A $C 8 8 "$X" mapped
par c2wd-A $C 8 8 "$X" ram
par c2wd-B-while8-only $C 8 8 "$X,df2_while_rounds=8" mapped
par c2wd-B-gather-only $C 8 8 "$X,ple_gpu_gather=1" mapped
par c2wd-D-adaptive-t8 $C 8 8 "$X,df2_adaptive=1,df2_row_budget=32,df2_busy_slots=24,df2_busy_window=2"
par treefix-C-tree12 $F 8 8 "$X,$T"
par treefix-C-tree12 $F 8 8 "$X,$T" mapped
python3 cmp_i8.py
perf c2wd-B-while8-gather-ram $C $CSRC "df2_max_t=8,$X,$W" ram
perf c2wd-A-t8-mapped $C $CSRC "df2_max_t=8,$X" mapped
perf c2wd-A-t8-ram $C $CSRC "df2_max_t=8,$X" ram
perf c2wd-B-while8-only-mapped $C $CSRC "df2_max_t=8,$X,df2_while_rounds=8" mapped
perf c2wd-B-gather-only-mapped $C $CSRC "df2_max_t=8,$X,ple_gpu_gather=1" mapped
CONC=1 perf treefix-C-tree12 $F $CSRC "df2_max_t=8,$X,$T"
perf c2wd-B-while8-gather-mapped-r2 $C $CSRC "df2_max_t=8,$X,$W" mapped
perf c2wd-D-adaptive-t40-r2 $C $CSRC "df2_max_t=40,$X,df2_adaptive=1,df2_row_budget=32,df2_busy_slots=24,df2_busy_window=2"
perf c2wd-D-adaptive-t8 $C $CSRC "df2_max_t=8,$X,df2_adaptive=1,df2_row_budget=32,df2_busy_slots=24,df2_busy_window=2"
perf c2wd-A-t40-r2 $C $CSRC "df2_max_t=40,$X"
perf P-ctrl2-t40 $P $PSRC "df2_max_t=40,$X"
perf P-ctrl3-t8 $P $PSRC "df2_max_t=8,$X"
python3 summ_i8.py
echo PHASE3DONE
