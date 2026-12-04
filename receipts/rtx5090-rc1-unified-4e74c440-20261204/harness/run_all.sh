#!/bin/bash
# Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)
# Item #91 cold ABBA: base 1a4c7f07 / RC 4e74c440 / RC / base
H=/home/lasse/qwen4-work/item91-screen
B=$H/bins/basalt-base-1a4c7f07; C=$H/bins/basalt-rc-4e74c440
for kind in dec pf; do
  bash $H/harness/run_leg.sh $kind-B1 $B basalt-1a4c7f07 $kind
  bash $H/harness/run_leg.sh $kind-C1 $C basalt-rc1-4e74c440 $kind
  bash $H/harness/run_leg.sh $kind-C2 $C basalt-rc1-4e74c440 $kind
  bash $H/harness/run_leg.sh $kind-B2 $B basalt-1a4c7f07 $kind
done
echo ALL_DONE
