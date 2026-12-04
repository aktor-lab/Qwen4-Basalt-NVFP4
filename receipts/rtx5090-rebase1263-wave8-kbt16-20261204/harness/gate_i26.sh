#!/bin/bash
# Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)
# usage: gate_i26.sh <gate-tag> <parity-tag> <width> <extra-exp> <bx-arm-r1> <bx-arm-r2> <champ-c1> <champ-c8>
# fast_gate.py Tier-1 (parity) and Tier-2 (--parity-first + warmed 8K c=1/c=8) over the cells and receipts of this
# session (nothing is re-run or re-timed). Reference IDs: af7153c7 spec-0 oracle. Perf = mean of the two fixed-prompt
# (bench_exact.py) runs of the arm; thresholds = same-session 40b560297b mean from the same harness.
set -u
g=$1; pt=$2; w=$3; extra=$4; a1=$5; a2=$6; c1=$7; c8=$8
H=~/qwen4-work/item26-screen; cd $H; C=bins/i26/w8hc; K=6bd4e4148035c62dc48501e44976f39dec952ab3
p0="python3 $H/parity_i26.py --tag w8hc --binary $C --spec 0 --width 0"
p8="python3 $H/parity_i26.py --tag $pt --binary $C --spec 8 --width $w --extra-exp \"$extra\""
python3 $H/fast_gate.py --candidate $K --track basalt --arch sm_120 --tier 1 --parity-first --timeout 120 \
  --parity-cmd-spec0 "$p0" --parity-cmd-spec8 "$p8" --out gates/$g.tier1.json > gates/$g.tier1.stdout 2>&1
echo "TIER1 $g rc=$? $(python3 -c "import json;d=json.load(open(\"gates/$g.tier1.json\"));print(d[\"status\"],json.dumps(d[\"stage2_parity\"][\"checks\"]))" 2>&1 | cut -c1-300)"
python3 $H/fast_gate.py --candidate $K --track basalt --arch sm_120 --tier 2 --parity-first --timeout 900 \
  --champion-c1 $c1 --champion-c8 $c8 --max-regression-pct 2.0 --parity-cmd-spec0 "$p0" --parity-cmd-spec8 "$p8" \
  --perf-cmd "python3 $H/bx_mean.py $a1 $a2" --out gates/$g.tier2.json > gates/$g.tier2.stdout 2>&1
echo "TIER2 $g rc=$? $(python3 -c "import json;d=json.load(open(\"gates/$g.tier2.json\"));print(d[\"status\"],d.get(\"failed_stage\"),json.dumps(d[\"stage1_perf\"]))" 2>&1 | cut -c1-500)"
