"""Item #233 Tier-2 perf adapter for fast_gate.py: emits the candidate's pooled ABBA+BAAB cold-H0 and warm agg decode
(c=1 and c=8, 2K calibrated + 128, DFlash2 t=16) from bench233-final-analysis.json. Champion thresholds = baseline 54714cdb means.
Keys keep fast_gate's 8k_* names; the context is the 2K calibrated prompt (prefill skipped per owner policy).
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
argv: METRIC(h0_agg_decode|warm_agg_decode) ARM(cand|base)"""
import json, sys
m, arm = sys.argv[1], sys.argv[2]
a = json.load(open('/home/lasse/qwen4-bench/item233/logs/bench233-final-analysis.json'))
print(json.dumps({'8k_c1_tok_s': a['c1']['metrics'][m][f'{arm}_mean'], '8k_c8_tok_s': a['c8']['metrics'][m][f'{arm}_mean']}))
