#!/usr/bin/env bash
# Internal run release-gate extras on DGX Spark #6: long-context retrieval + concurrent soak, control A = public cea5baa9 then B = stack 829a9755.
# Lasse (Maxrio9) & Niklas Lenz (Nipale-ai), equal collaborators.
set -uo pipefail
I=<work>/qwen4-work/run; OUT=$I/out/longsoak
export PATH=$HOME/venv-fitq/bin:$PATH
mkdir -p $OUT
for s in A B; do
  src=$I/src; [ $s = A ] && src=$I/srcA
  if [ -f $OUT/$s/arm_summary.json ]; then echo "cached $s"; continue; fi
  echo "=== longsoak $s ($(date -u +%T)) ==="
  python3 $I/h/longsoak_arm324.py --out-dir $OUT/$s --binary $(cat $I/bin$s.txt) --src $src ${DUR:+--duration-s $DUR}; echo "arm $s rc=$?"
  for t in retrieval soak; do [ -f $OUT/$s/$t.json ] && python3 -c 'import json,sys;d=json.load(open(sys.argv[1]));d.pop("rows",None);d.pop("args",None);print(sys.argv[2],json.dumps(d))' $OUT/$s/$t.json "$s/$t"; done
done
echo LONGSOAK_COMPLETE
