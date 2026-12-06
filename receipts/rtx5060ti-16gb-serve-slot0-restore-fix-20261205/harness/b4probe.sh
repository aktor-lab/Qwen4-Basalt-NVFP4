#!/bin/bash
# Internal run: bgen4 slot-0 tail divergence probe (profile B, new=256), old vs dbg. Lasse (Maxrio9) and Niklas Lenz (Nipale-ai) equal collaborators.
cd <work>/qwen4-bench/run
until grep -q ABBA_DONE logs/abba.out 2>/dev/null; do sleep 20; done
P="bgen:W0,W1,W2,W3"; B=<work>/qwen4-bench/run/bin
for t in; do b=${t%%:*}; c=${t#*:}
  TMO=900 ./run360.sh p4-$b-$c $c-d1-256 "$P" $B/$b > logs/p4-$b-$c.wrapper 2>&1; echo p4-$b-$c rc=$?; done
DBG360=1 TMO=900 ./run360.sh p4-dbg-B-df2 B-df2-d1-256 "$P" $B/dbg > logs/p4-dbg-B-df2.wrapper 2>&1; echo p4-dbg-B-df2 rc=$?
echo PROBE_DONE
