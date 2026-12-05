#!/bin/bash
# Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)
# Internal run phase 1: kernel parity tests, then token-ID parity cells for every arm (parity first, no timing yet).
. <work>/qwen4-work/screen/lib_i8.sh; echo $$ > driver.pgid
chmod +x c2wd.native_grouped_parity c2wd.q80_vhead_parity
timeout 300 ./c2wd.native_grouped_parity > gates/native_grouped_parity.log 2>&1; echo "KTEST native_grouped_parity rc=$?"
timeout 300 ./c2wd.q80_vhead_parity 20000 3 > gates/q80_vhead_parity.log 2>&1; echo "KTEST q80_vhead_parity rc=$?"
X="df2_solo_policy=0"
par c2wd-A $C 0 0 ""
par c2wd-A $C 8 8 "$X"
par c2wd-A-t40 $C 8 40 "$X"
par c2wd-B-while8-gather $C 8 8 "$X,df2_while_rounds=8,ple_gpu_gather=1" mapped
par c2wd-B-while8-gather $C 8 8 "$X,df2_while_rounds=8,ple_gpu_gather=1" direct
par c2wd-C-tree12 $C 8 8 "$X,df2_tree_nodes=12,df2_tree_min_p=0.04"
par c2wd-D-adaptive $C 8 40 "$X,df2_adaptive=1,df2_row_budget=32,df2_busy_slots=24,df2_busy_window=2"
python3 cmp_i8.py
echo PHASE1DONE
