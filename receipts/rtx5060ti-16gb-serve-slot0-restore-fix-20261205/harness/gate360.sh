#!/bin/bash
# Internal run exact gate on RTX 5060 Ti box (GPU 0 only): --deterministic-parity DF2 vs --spec 0, c=1 (solo) / bgen4 / bgen8,
# both profiles, two request orders and two profile orders, 256 greedy tokens, logprobs=5.
#   G1 (profiles 2a49b086 then ac2ea854): solo x4, bgen4, bgen8, bgen8 (back to back), solo W0
#   G2 (profiles ac2ea854 then 2a49b086): bgen8, bgen4, solo x4, bgen8
# argv: PFX BINDIR. Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
set -u
cd <work>/qwen4-bench/run
pfx=$1; bin=$2
for p in A B; do for m in df2 spec0; do python3 -c "
import json; d=json.load(open('cfg/$p-$m-d1.json')); d['new']=256; json.dump(d,open('cfg/$p-$m-d1-256.json','w'))"; done; done
W8=W0,W1,W2,W3,W4,W5,W6,W7; W4=W0,W1,W2,W3
G1="solo:W0;solo:W1;solo:W2;solo:W3;bgen:$W4;bgen:$W8;bgen:$W8;solo:W0"
G2="bgen:$W8;bgen:$W4;solo:W0;solo:W1;solo:W2;solo:W3;bgen:$W8"
for t in G1:A-df2 G1:A-spec0 G1:B-df2 G1:B-spec0 G2:B-df2 G2:B-spec0 G2:A-df2 G2:A-spec0; do
  g=${t%%:*}; c=${t#*:}; plan=$G1; [ $g = G2 ] && plan=$G2
  TMO=1500 ./run360.sh $pfx-$g-$c $c-d1-256 "$plan" $bin > logs/$pfx-$g-$c.wrapper 2>&1; echo $pfx-$g-$c rc=$?
done
echo GATE_DONE
