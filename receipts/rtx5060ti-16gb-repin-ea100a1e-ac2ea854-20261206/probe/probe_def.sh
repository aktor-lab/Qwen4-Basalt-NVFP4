#!/bin/bash
# Internal run follow-up on RTX 5060 Ti box (GPU 0 only): shipped default mode (no --deterministic-parity), start.sh 16gb command at
# --max-running 8, 64 greedy tokens, logprobs=5. Per (binary, profile+mode): 4 fresh-server launches (one solo request each,
# W0..W3) and 2 busy-round launches (bgen8 then 4 solos, twice; order X and reversed order Y).
# Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
cd <work>/qwen4-bench/run
B=<work>/qwen4-bench/run/bin
X="bgen:W0,W1,W2,W3,W4,W5,W6,W7;solo:W0;solo:W1;solo:W2;solo:W3;bgen:W4,W5,W6,W7,W0,W1,W2,W3;solo:W0;solo:W1;solo:W2;solo:W3"
Y="bgen:W7,W6,W5,W4,W3,W2,W1,W0;solo:W3;solo:W2;solo:W1;solo:W0;bgen:W0,W1,W2,W3,W4,W5,W6,W7;solo:W3;solo:W2;solo:W1;solo:W0"
for bin in fix2 stock; do d=$B/$bin; [ $bin = stock ] && d=<work>/qwen4-bench/run/cas/base
  for c in B-df2-def A-df2-def B-mtp-def; do
    for k in 0 1 2 3; do t=dp-$bin-$c-fresh$k; TMO=600 ./run_probe.sh $t $c "solo:W$k" $d > logs/$t.wrapper 2>&1; echo $t rc=$?; done
    for o in X Y; do t=dp-$bin-$c-busy$o; p=$X; [ $o = Y ] && p=$Y
      TMO=900 ./run_probe.sh $t $c "$p" $d > logs/$t.wrapper 2>&1; echo $t rc=$?; done
  done
done
echo PROBE_DEF_DONE
