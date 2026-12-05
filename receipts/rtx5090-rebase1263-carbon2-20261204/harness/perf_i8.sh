#!/bin/bash
# Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)
# Internal run warmed 8K perf (same protocol as internal run): c=1,4,8 x code/prose/structured x reps 3 x 400 tok, exact 8192 prompt tokens.
# usage: perf_i8.sh <arm> <binary> <spec> <exp> <ple> <kv>   -> JSON {8k_c1_tok_s, 8k_c8_tok_s, 8k_c4_tok_s}
set -eu
arm=$1; bin=$2; spec=$3; exp=$4; ple=$5; kv=$6
cd <work>/qwen4-work/lane3-dflash2
export PCACHE=prompt-cache-r1263 SANITY=1
if [[ ! -s speed/$arm/receipt.json ]]; then
  rm -rf "speed/$arm"
  ./run_speed_i4.sh "$arm" "$bin" "$spec" "$exp" "$ple" "$kv" 16384 8 8192 "${CONC:-1,4,8}" "${WL:-code,prose,structured}" "${REPS:-3}" "${MAXTOK:-400}" >/dev/null 2>"speed-$arm.err" || { tail -5 "speed-$arm.err" >&2; tail -20 "speed/$arm/server.log" >&2; exit 1; }
fi
python3 - "speed/$arm/receipt.json" <<'PY'
import json,sys,statistics as s
r=json.load(open(sys.argv[1])); o={}
def m(c,k):
    v=[x[k] for x in r["cells"] if x["concurrency"]==c]
    return round(s.mean(v),2) if v else None
o["8k_c1_tok_s"]=m(1,"median_stream_tok_s"); o["8k_c8_tok_s"]=m(8,"median_agg_tok_s")
if m(4,"median_agg_tok_s"): o["8k_c4_tok_s"]=m(4,"median_agg_tok_s")
print(json.dumps(o))
PY
