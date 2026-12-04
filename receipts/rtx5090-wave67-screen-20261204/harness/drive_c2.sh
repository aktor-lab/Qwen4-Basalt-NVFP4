#!/bin/bash
echo $$ > driver.pgid
B=bins/w67/wave5-carbon2; C=f13df5e293; base="df2_max_t=8,df2_solo_policy=0"
./gate.sh c2-default-f13df5e2 $B $C "$base"
./gate.sh c2-while8-f13df5e2 $B $C "$base,df2_while_rounds=8"
./gate.sh c2-while8-mapped-f13df5e2 $B $C "$base,df2_while_rounds=8,ple_gpu_gather=1" mapped int8
./gate.sh c2-adaptive-f13df5e2 $B $C "$base,df2_adaptive=1"
./gate.sh c2-tree16-f13df5e2 $B $C "$base,df2_tree_nodes=16"
./gate.sh c2-while8-adaptive-mapped-f13df5e2 $B $C "$base,df2_while_rounds=8,ple_gpu_gather=1,df2_adaptive=1" mapped int8
./gate.sh ctrlA2-wave6full-deb13 bins/w67/ctrl-wave6full 4849207c8c "$base"
echo C2DONE
