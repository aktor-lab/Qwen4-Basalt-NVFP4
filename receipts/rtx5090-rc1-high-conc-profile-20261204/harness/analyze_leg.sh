#!/bin/bash
# Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)
cd /home/lasse/qwen4-work/item98-profile/nsys/$1 || exit 1
N=/opt/nvidia/nsight-systems/2026.1.3/bin/nsys
for r in c*.nsys-rep; do b=${r%.nsys-rep}
  [ -f ${b}_summary.json ] && continue
  nice -n 15 $N export --type sqlite --force-overwrite true -o $b.sqlite $r >/dev/null 2>&1
  nice -n 15 python3 ../../harness/nsys_analyze.py $b.sqlite ${b}_summary > /dev/null && echo "$1 $b ok"
done
