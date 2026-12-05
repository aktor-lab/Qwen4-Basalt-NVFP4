#!/usr/bin/env bash
# Internal run exact parity on DGX Spark #6 (GB10 sm_121a): B = RC3 GB10 stack 829a9755 (rebased on public cea5baa9) vs A = public cea5baa9.
# Modes spec0 (Plain) / spec8 (bundled DF2) / df2rel (--spec 8 --dflash2 RadixArk BF16) / df2nvfp4 / default (auto-DF2 path, 801d80df);
# 19 rows each (7 solo c=1 + bgen4 c=4 + bgen8 c=8 exactness probe = 4864 tok). Engines under memguard.sh 2.5/4s/1.0.
# Then tools/fast_gate.py --quality-mode exact --parity-first. Lasse (Maxrio9) & Niklas Lenz (Nipale-ai), equal collaborators.
set -uo pipefail
I=$HOME/qwen4-work/run; H=$I/h; OUT=$I/out/parity; CAS=$HOME/qwen4-cas
export PATH=$HOME/qwen4-work/run/venv/bin:$PATH
A=$(cat $I/binA.txt); B=$(cat $I/binB.txt)
mkdir -p $OUT
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,power.draw,temperature.gpu --format=csv > $OUT/gpu_preflight.csv 2>&1
for m in ${MODES:-spec0 spec8 df2rel df2nvfp4 default}; do
  if [ -f $OUT/A_$m/rows.json ] && [ -f $OUT/B_$m/rows.json ]; then echo "cached $m"; else
  echo "=== $m A ($(date -u +%T)) ==="; python3 $H/parity324.py --binary $A --out $OUT/A_$m --mode $m > $OUT/A_$m.json || { echo "LEG_FAIL A_$m"; exit 3; }
  echo "=== $m B ($(date -u +%T)) ==="; python3 $H/parity324.py --binary $B --out $OUT/B_$m --mode $m --ref-rows $OUT/A_$m/rows.json > $OUT/B_$m.json || { echo "LEG_FAIL B_$m"; exit 3; }
  fi
  python3 -c 'import json,sys;d=json.load(open(sys.argv[1]));print(sys.argv[2],"rows",d["matched_rows"],"/",d["row_count"],"tokens",d["matched_tokens"],"/",d["token_count"],"drafter",d["drafter_lines"][:2])' $OUT/B_$m.json $m
done
python3 $H/parity_gate324.py $OUT spec0 > $OUT/spec0_parity.json
python3 $H/parity_gate324.py $OUT spec8,df2rel,df2nvfp4,default > $OUT/spec8_parity.json
python3 $H/parity_gate324.py $OUT spec0,spec8,df2rel,df2nvfp4,default | python3 -c 'import json,sys;d=json.load(sys.stdin);d.pop("token_ids");d.pop("reference_token_ids");print(json.dumps(d,indent=1))' > $OUT/parity_summary.json
cat $OUT/parity_summary.json
python3 $I/q/tools/fast_gate.py --candidate $(git -C $I/src rev-parse HEAD) --track basalt --arch sm_121 \
  --tier 1 --quality-mode exact --parity-first --timeout 120 \
  --parity-cmd-spec0 "cat $OUT/spec0_parity.json" --parity-cmd-spec8 "cat $OUT/spec8_parity.json" \
  --parent-binary $A --candidate-binary $B --cas-root $CAS --out $I/out/fast_gate_tier1.json
echo "fast_gate tier1 rc=$?"
python3 -c 'import json;d=json.load(open("'$I'/out/fast_gate_tier1.json"));print("TIER1",d["status"],d.get("toolchain_check",{}).get("status"))'
echo PARITY_COMPLETE
