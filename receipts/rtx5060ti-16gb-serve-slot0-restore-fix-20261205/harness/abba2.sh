#!/bin/bash
# Internal run decode ABBA on RTX 5060 Ti box (GPU 0 only): old = 6278d542 rebuilt with the fix toolchain (963a23b8), new = 6278d542 + a9a12277 + ea100a1e (8ee1a06a).
# Shipped 16 GB config (profile 2a49b086, external RadixArk DF2, no --deterministic-parity), measure349.py bench plan
# (one 32-token warmup, then prose/code/conv/structured x REPS, 256 greedy tokens), c=1 (6,300 slots) and c=8 (5,600 slots), A B B A.
# Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
cd <work>/qwen4-bench/run
O=<work>/qwen4-bench/run/bin/base; N=<work>/qwen4-bench/run/bin/fix2
until grep -q GATE_DONE logs/gate-rc3fix2.out 2>/dev/null; do sleep 15; done
for c in 1 8; do s=6300; [ $c = 8 ] && s=5600
  for t in A1:$O B1:$N B2:$N A2:$O; do tag=abba2-c$c-${t%%:*}; TMO=1500 ./runbench.sh $tag ${t#*:} bench A df2 $c $s 0 2 256 > logs/$tag.wrapper 2>&1; echo $tag rc=$?; done
done
echo ABBA_DONE
