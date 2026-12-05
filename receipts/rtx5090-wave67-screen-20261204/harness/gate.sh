#!/bin/bash
# Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)
# usage: gate.sh <tag> <binary> <commit> <exp-for-spec8> [ple] [kv]
# Tier-1 (parity only) then Tier-2 (--parity-first + warmed 8K c=1/c=8) through fast_gate.py.
set -u
tag=$1; bin=$2; commit=$3; exp=$4; ple=${5:-direct}; kv=${6:-int8}
H=<work>/qwen4-work/wave67-screen; cd $H
width=$(sed -n 's/.*df2_max_t=\([0-9]*\).*/\1/p' <<<"$exp"); extra=$(sed 's/df2_max_t=[0-9]*,\?//' <<<"$exp")
p0="python3 $H/parity_cmd.py --tag $tag --binary $bin --spec 0 --width 0 --ple $ple --kv $kv"
p8="python3 $H/parity_cmd.py --tag $tag --binary $bin --spec 8 --width $width --ple $ple --kv $kv --extra-exp '$extra'"
python3 $H/fast_gate.py --candidate "$commit" --track basalt --arch sm_120 --tier 1 --parity-first --timeout 120 \
  --parity-cmd-spec0 "$p0" --parity-cmd-spec8 "$p8" --out gates/$tag.tier1.json > gates/$tag.tier1.stdout 2>&1
t1=$?
echo "TIER1 $tag rc=$t1 $(python3 -c "import json;d=json.load(open('gates/$tag.tier1.json'));print(d['status'],json.dumps(d['stage2_parity']['checks']))" 2>&1)"
[[ $t1 -eq 0 ]] || { tail -3 gates/$tag.tier1.stdout; exit 1; }
python3 $H/fast_gate.py --candidate "$commit" --track basalt --arch sm_120 --tier 2 --parity-first --timeout 900 \
  --champion-c1 ${CHAMP_C1:-426.25} --champion-c8 ${CHAMP_C8:-434.22} --max-regression-pct ${MAXREG:-2.0} \
  --parity-cmd-spec0 "$p0" --parity-cmd-spec8 "$p8" \
  --perf-cmd "$H/perf_cmd.sh w67-$tag $bin 8 '$exp' $ple $kv" --out gates/$tag.tier2.json > gates/$tag.tier2.stdout 2>&1
t2=$?
echo "TIER2 $tag rc=$t2 $(python3 -c "import json;d=json.load(open('gates/$tag.tier2.json'));print(d['status'],d['failed_stage'],json.dumps(d['stage1_perf'].get('cells')))" 2>&1)"
[[ $t2 -eq 0 ]] || tail -3 gates/$tag.tier2.stdout
