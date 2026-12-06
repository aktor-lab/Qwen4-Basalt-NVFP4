#!/bin/bash
# Internal run final queue on RTX 5060 Ti box: gate fix2 (6278d542+a9a12277+ea100a1e), gate rc3fix2 (64e8fc2a+cd4b39af+30348c81), then ABBA old vs fix2.
# Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
cd <work>/qwen4-bench/run
until grep -q PROBE_DONE logs/b4probe.out 2>/dev/null; do sleep 20; done
./gate360.sh fix2 <work>/qwen4-bench/run/bin/fix2 > logs/gate-fix2.out 2>&1
./gate360.sh rc3fix2 <work>/qwen4-bench/run/bin/rc3fix2 > logs/gate-rc3fix2.out 2>&1
./abba2.sh > logs/abba2.out 2>&1
echo Q2_DONE >> logs/abba2.out
