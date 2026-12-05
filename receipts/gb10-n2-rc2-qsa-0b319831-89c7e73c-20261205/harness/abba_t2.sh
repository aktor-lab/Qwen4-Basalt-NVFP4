#!/usr/bin/env bash
# Item #281 cold A1 -> B1 -> B2 -> A2 8K iterate ABBA on DGX Spark #6 (GB10 sm_121a), --drafter dflash2-nvfp4,
# prose/code/conv/structured x c=1/4/8, then fast_gate --tier 2 --quality-mode exact --parity-first.
# Lasse (Maxrio9) & Niklas Lenz (Nipale-ai).
set -uo pipefail
I=$HOME/qwen4-work/item281; H=$I/h; OUT=$I/out; CAS=$HOME/qwen4-cas
export PATH=$HOME/venv-fitq/bin:$PATH  # serve deps (jinja2), same venv as Item #257
A=$CAS/45dcccaba42342d14138757a5923579fa6587c9fee83f9a4b530e8e31a21560f/basalt
B=$(cat $I/cand_bin.txt)
ABA=$OUT/aba; rm -rf $ABA; mkdir -p $ABA; rm -f $I/cal-cache.json
run() { echo "=== $1 ($(date -u +%T)) ==="; python3 $H/run_arm281.py --out-dir $ABA/$1 --binary $2 --commit $3 --side $4 --leg-name $1 --src $5 --drafter-flag dflash2-nvfp4 --concurrency 1,4,8 || echo "ARM_RC_NONZERO $1"; }
run A1_parent $A 6278d542 A $I/srcA
run B1_cand   $B 89c7e73c B $I/src
run B2_cand   $B 89c7e73c B $I/src
run A2_parent $A 6278d542 A $I/srcA
python3 $H/aggregate281.py $ABA $OUT/aba_summary.json $OUT/perf_for_gate.json
C1=$(python3 -c 'import json;print(json.load(open("'$OUT'/perf_for_gate.json"))["base_8k_c1_tok_s"])')
C8=$(python3 -c 'import json;print(json.load(open("'$OUT'/perf_for_gate.json"))["base_8k_c8_tok_s"])')
python3 $I/q/tools/fast_gate.py --candidate 89c7e73cfc2722d800c53ccd7794b64933ae0e9d --track basalt --arch sm_121 \
  --tier 2 --quality-mode exact --parity-first --timeout 120 --champion-c1 $C1 --champion-c8 $C8 --max-regression-pct 2.0 \
  --parity-cmd-spec0 "cat $OUT/parity/spec0_parity.json" --parity-cmd-spec8 "cat $OUT/parity/spec8_parity.json" \
  --perf-cmd "cat $OUT/perf_for_gate.json" --parent-binary $A --candidate-binary $B --cas-root $CAS --out $OUT/fast_gate_tier2.json
echo "fast_gate tier2 rc=$?"
python3 -c 'import json;d=json.load(open("'$OUT'/fast_gate_tier2.json"));print("TIER2",d["status"],json.dumps(d.get("stage1_perf")))'
echo ITEM281_ABBA_COMPLETE
