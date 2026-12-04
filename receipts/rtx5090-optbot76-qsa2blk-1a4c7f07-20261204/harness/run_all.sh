#!/bin/bash
# Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)
H=/home/lasse/qwen4-work/item77-screen
B=$H/bins/basalt-base-6fea4593; C=$H/bins/basalt-cand-1a4c7f07
for kind in pf dec; do
  bash $H/harness/run_leg.sh $kind-B1 $B basalt-6fea4593 $kind
  bash $H/harness/run_leg.sh $kind-C1 $C basalt-1a4c7f07 $kind
  bash $H/harness/run_leg.sh $kind-C2 $C basalt-1a4c7f07 $kind
  bash $H/harness/run_leg.sh $kind-B2 $B basalt-6fea4593 $kind
done
echo ALL_DONE
