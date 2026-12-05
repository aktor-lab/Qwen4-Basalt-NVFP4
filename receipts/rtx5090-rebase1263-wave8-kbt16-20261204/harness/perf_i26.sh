#!/bin/bash
# Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)
# usage: perf_i26.sh <arm> <binary> <spec> <exp> <ple> <kv>  -> JSON of mean-over-workload medians (decode = pure, e2e = incl. prefill)
set -eu
arm=$1
cd <work>/qwen4-work/lane3-dflash2
if [[ ! -s speed/$arm/receipt.json ]]; then
  rm -rf "speed/$arm"
  <work>/qwen4-work/screen/run_speed_i26.sh "$@" >/dev/null 2>"speed-$arm.err" || { tail -5 "speed-$arm.err" >&2; tail -20 "speed/$arm/server.log" >&2; tail -5 "speed/$arm/harness.log" >&2; exit 1; }
fi
python3 - "speed/$arm/receipt.json" <<'PY'
import json,sys,statistics as s
r=json.load(open(sys.argv[1])); o={"valid":all(x["valid"] for x in r["cells"])}
for c in sorted({x["concurrency"] for x in r["cells"]}):
    cs=[x for x in r["cells"] if x["concurrency"]==c]
    o[f"c{c}_decode_tok_s"]=round(s.mean(x["median_stream_tok_s"] if c==1 else x["median_agg_decode_tok_s"] for x in cs),2)
    o[f"c{c}_e2e_tok_s"]=round(s.mean(x["median_agg_tok_s"] for x in cs),2)
print(json.dumps(o))
PY
