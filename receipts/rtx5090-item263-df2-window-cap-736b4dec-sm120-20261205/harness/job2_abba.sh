#!/bin/bash
# Item #263 system-a job 2: --profile iterate cold A1->B1->B2->A2 (DF2 c=1,4,8 + Plain c=8), analysis, fast_gate Tier 2.
# A = 32a97ea7 (RC2 6278d542) + BASE_EXP; B = 736b4dec sm_120 CAS + BASE_EXP + df2_c4_cap=16.
# Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai). Pre-built CAS binaries only; no builds.
set -euo pipefail
D=/home/lasse/qwen4-work/item263-df2-window-cap-736b4dec
H=$D/harness
cd $D
sha256sum -c binaries.sha256
python3 -u $H/abba_item263.py
python3 $H/analyze_item263.py > $D/speed/analysis.json
python3 - <<'PY'
import json
D="/home/lasse/qwen4-work/item263-df2-window-cap-736b4dec"
a=json.load(open(f"{D}/speed/analysis.json"))
df2=a["cap16-df2-c1c4c8"]["cells"]; pl=a["cap16-plain-c8"]["cells"]
def m(c,leg,k): return c[k][leg]
perf={
 "8k_c1_tok_s": round((df2["1"]["median_stream_tok_s"]["B1"]+df2["1"]["median_stream_tok_s"]["B2"])/2,3),
 "8k_c8_tok_s": round((df2["8"]["median_agg_tok_s"]["B1"]+df2["8"]["median_agg_tok_s"]["B2"])/2,3),
 "base_8k_c1_tok_s": round((df2["1"]["median_stream_tok_s"]["A1"]+df2["1"]["median_stream_tok_s"]["A2"])/2,3),
 "base_8k_c8_tok_s": round((df2["8"]["median_agg_tok_s"]["A1"]+df2["8"]["median_agg_tok_s"]["A2"])/2,3),
}
json.dump(perf,open(f"{D}/speed/perf_for_gate.json","w"),indent=2)
print(json.dumps(perf))
for name,cells in (("DF2",df2),("PLAIN",pl)):
    for c,r in cells.items():
        print(name,"c=%s"%c,{k:(v["delta_pct"],v["A_spread_pct"],v["B_gt_maxA"],v["B_lt_minA"]) for k,v in r.items() if isinstance(v,dict) and "delta_pct" in v and k!="ms_per_win_c1_server_rows"})
PY
c1=$(python3 -c "import json;print(json.load(open('$D/speed/perf_for_gate.json'))['base_8k_c1_tok_s'])")
c8=$(python3 -c "import json;print(json.load(open('$D/speed/perf_for_gate.json'))['base_8k_c8_tok_s'])")
set +e
python3 $H/fast_gate.py --candidate 736b4dec48bc79e4ab8f7af3b73dd498aadd1dc1-sm120-cap16 --track basalt --arch sm_120 --tier 2 \
  --quality-mode exact --parity-first \
  --parity-cmd-spec0 "python3 $H/parity_item263.py spec0" --parity-cmd-spec8 "python3 $H/parity_item263.py spec8" \
  --perf-cmd "cat $D/speed/perf_for_gate.json" --champion-c1 $c1 --champion-c8 $c8 --max-regression-pct 1.0 --timeout 600 \
  --out $D/parity/gate_tier2.json
RC=$?; echo "TIER2_RC=$RC"; exit $RC
