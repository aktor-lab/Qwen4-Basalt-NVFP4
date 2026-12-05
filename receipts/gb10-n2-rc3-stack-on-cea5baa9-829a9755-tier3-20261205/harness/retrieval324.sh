#!/usr/bin/env bash
# Internal run long-context retrieval rerun after the per-context calibration fix (the first pass overshot 64K by 3.1-3.4% and sent
# 136,512 tokens at "128K" > the 132,096 window -> HTTP 400). Order reversed B -> A to check the first pass's A-vs-B prefill gap.
# Lasse (Maxrio9) & Niklas Lenz (Nipale-ai), equal collaborators.
set -uo pipefail
I=<work>/qwen4-work/run; OUT=$I/out/longsoak/retrieval_rerun
export PATH=$HOME/venv-fitq/bin:$PATH
mkdir -p $OUT
for s in B A; do
  src=$I/src; [ $s = A ] && src=$I/srcA
  if [ -f $OUT/$s/arm_summary.json ]; then echo "cached $s"; continue; fi
  echo "=== retrieval $s ($(date -u +%T)) ==="
  python3 $I/h/longsoak_arm324.py --out-dir $OUT/$s --binary $(cat $I/bin$s.txt) --src $src --tests retrieval; echo "arm $s rc=$?"
  grep '^{' $OUT/$s/retrieval.log | cut -c1-220
  python3 -c 'import json,sys;d=json.load(open(sys.argv[1]));print(sys.argv[2],"pass",d["pass"],d["needles_found"],"/",d["needles_total"],d["per_context_calibration"])' $OUT/$s/retrieval.json $s
done
echo RETRIEVAL_COMPLETE
