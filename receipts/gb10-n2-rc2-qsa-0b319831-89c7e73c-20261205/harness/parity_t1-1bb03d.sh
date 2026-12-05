#!/usr/bin/env bash
# Item #281 Tier-1 exact parity on DGX Spark #6 (GB10 sm_121a): 89c7e73c (B) vs RC2 6278d542 (A),
# modes spec0 / spec8 (bundled BF16 DF2) / default (no flag: no drafting on raw --serve) / dflash2-nvfp4, 19 rows each (7 solo + bgen4 + bgen8 = 4864 tok).
# Each engine under memguard.sh 2.5/4s/1.0 (inside parity281.py). Lasse (Maxrio9) & Niklas Lenz (Nipale-ai).
set -uo pipefail
I=$HOME/qwen4-work/item281; H=$I/h; OUT=$I/out/parity; CAS=$HOME/qwen4-cas
export PATH=$HOME/qwen4-work/item253/venv/bin:$PATH
A=$CAS/45dcccaba42342d14138757a5923579fa6587c9fee83f9a4b530e8e31a21560f/basalt
B=$(cat $I/cand_bin.txt)
mkdir -p $OUT
sha256sum $A $B | tee $I/out/cas_sha256.txt
for m in ${MODES:-spec0 spec8 default df2nvfp4}; do
  if [ -f $OUT/A_$m/rows.json ] && [ -f $OUT/B_$m/rows.json ]; then echo "cached $m"; else
  echo "=== $m A ==="; python3 $H/parity281.py --binary $A --out $OUT/A_$m --mode $m > $OUT/A_$m.json || { echo "LEG_FAIL A_$m"; exit 3; }
  echo "=== $m B ==="; python3 $H/parity281.py --binary $B --out $OUT/B_$m --mode $m --ref-rows $OUT/A_$m/rows.json > $OUT/B_$m.json || { echo "LEG_FAIL B_$m"; exit 3; }
  fi
  python3 -c 'import json,sys;d=json.load(open(sys.argv[1]));print(sys.argv[2],"rows",d["matched_rows"],"/",d["row_count"],"tokens",d["matched_tokens"],"/",d["token_count"])' $OUT/B_$m.json $m
done
python3 $H/parity_gate281.py $OUT spec0 > $OUT/spec0_parity.json
python3 $H/parity_gate281.py $OUT spec8,df2nvfp4 > $OUT/spec8_parity.json
python3 $H/parity_gate281.py $OUT spec0,spec8,default,df2nvfp4 | python3 -c 'import json,sys;d=json.load(sys.stdin);d.pop("token_ids");d.pop("reference_token_ids");print(json.dumps(d,indent=1))' > $OUT/parity_summary.json
cat $OUT/parity_summary.json
python3 $I/q/tools/fast_gate.py --candidate 89c7e73cfc2722d800c53ccd7794b64933ae0e9d --track basalt --arch sm_121 \
  --tier 1 --quality-mode exact --parity-first --timeout 120 \
  --parity-cmd-spec0 "cat $OUT/spec0_parity.json" --parity-cmd-spec8 "cat $OUT/spec8_parity.json" \
  --parent-binary $A --candidate-binary $B --cas-root $CAS --out $I/out/fast_gate_tier1.json
echo "fast_gate tier1 rc=$?"
python3 -c 'import json;d=json.load(open("'$I'/out/fast_gate_tier1.json"));print("TIER1",d["status"],d.get("toolchain_check",{}).get("status"))'
echo ITEM281_T1_COMPLETE
