#!/bin/bash
echo $$ > driver.pgid
B=bins/w67/wave5-carbon2; C=f13df5e293; base="df2_max_t=8,df2_solo_policy=0"
for n in 12 9; do
  python3 fast_gate.py --candidate $C --tier 1 --parity-first --timeout 120 --out gates/c2-tree$n-f13df5e2.tier1.json \
   --parity-cmd-spec0 "python3 $PWD/parity_cmd.py --tag c2-default-f13df5e2 --binary $B --spec 0 --width 0" \
   --parity-cmd-spec8 "python3 $PWD/parity_cmd.py --tag c2-tree$n-f13df5e2 --binary $B --spec 8 --width 8 --extra-exp df2_solo_policy=0,df2_tree_nodes=$n" > gates/c2-tree$n-f13df5e2.tier1.stdout 2>&1
  echo "TIER1 c2-tree$n rc=$? $(tail -1 trials/c2-tree$n-f13df5e2-direct-int8-8-short/wire.log | cut -c1-80)"
done
./gate.sh c2-adaptive-busy8w1-f13df5e2 $B $C "$base,df2_adaptive=1,df2_busy_slots=8,df2_busy_window=1"
echo XDONE
