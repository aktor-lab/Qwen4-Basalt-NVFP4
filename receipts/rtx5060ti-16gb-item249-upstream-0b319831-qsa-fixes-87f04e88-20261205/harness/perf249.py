"""Item #249 Tier-2 perf adapter for fast_gate.py: emits pooled o1+o2 agg decode (c=1 and c=8, 2K calibrated + 128 at
--max-context 8192, DFlash2 t=16) for one arm and slot count from bench249-analysis.json. Keys keep fast_gate's 8k_* names.
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
argv: METRIC(h0_agg_decode|warm_agg_decode) ARM(cand|base|champ) SLOTS(128|256)"""
import json, sys
m, arm, slots = sys.argv[1], sys.argv[2], sys.argv[3]
a = json.load(open('/home/lasse/qwen4-bench/item249/logs/bench249-analysis.json'))
print(json.dumps({'8k_c1_tok_s': a[f'S{slots}-c1']['metrics'][m][f'{arm}_mean'],
                  '8k_c8_tok_s': a[f'S{slots}-c8']['metrics'][m][f'{arm}_mean']}))
