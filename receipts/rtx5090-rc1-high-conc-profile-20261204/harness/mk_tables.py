import json, csv, math
P='/home/lasse/Work/projects/qwen4/qwen4-nvfp4-recipes/receipts/rtx5090-rc1-high-conc-profile-20261204/'
s=json.load(open(P+'speed/sweep_summary.json'))
f=lambda v,d=1: '—' if v is None else (f"{v:,.{d}f}")
print("| ctx | mode | c | Agg E2E tok/s | Agg decode tok/s (client) | Steady agg decode (engine) | Per-user decode | TTFT s | Eff. rows/window | ms/window | Cycle ms (win+between) | Passes/s | dl | Acc % | Peak VRAM MiB | Expert slots (min) | CPU experts/layer |")
print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for leg in ("df2-8k","plain-8k","df2-2k","plain-2k"):
  for c,r in sorted(s[leg].items(), key=lambda x:int(x[0])):
    ctx, mode = leg.split('-')[1].upper(), ('DF2' if leg.startswith('df2') else 'plain')
    pu = r.get('steady_per_user_tok_s') if int(c)>1 else r.get('client_stream_tok_s')
    print(f"| {ctx} | {mode} | {c} | {f(r['client_agg_e2e_tok_s'])} | {f(r['client_agg_decode_tok_s'])} | {f(r.get('steady_agg_decode_tok_s'))} | {f(pu)} | {f(r['ttft_s'],2)} | {f(r.get('eff_batch_rows'))} | {f(r.get('ms_per_window'),2)} | {f(r.get('cycle_ms'),1)} | {f(r.get('passes_s'))} | {f(r.get('dl'),2)} | {f(r.get('acceptance_pct'))} | {f(r.get('peak_vram_mib'),0)} | {r.get('min_expert_cache_slots') or 10240} | {f(r.get('cpu_experts_per_layer'))} |")
print()
print("| ctx | c | DF2 E2E | plain E2E | DF2 vs plain E2E | DF2 steady agg | plain steady agg | DF2 vs plain steady | DF2 rows vs plain rows | DF2 extra VRAM MiB |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for ctx in ("8k","2k"):
  for c in s[f"df2-{ctx}"]:
    a=s[f"df2-{ctx}"][c]; b=s[f"plain-{ctx}"].get(c)
    if not b: continue
    d=lambda x,y: f"{100*(x/y-1):+.1f}%" if x and y else '—'
    print(f"| {ctx.upper()} | {c} | {f(a['client_agg_e2e_tok_s'])} | {f(b['client_agg_e2e_tok_s'])} | **{d(a['client_agg_e2e_tok_s'],b['client_agg_e2e_tok_s'])}** | {f(a.get('steady_agg_decode_tok_s'))} | {f(b.get('steady_agg_decode_tok_s'))} | {d(a.get('steady_agg_decode_tok_s'),b.get('steady_agg_decode_tok_s'))} | {f(a.get('eff_batch_rows'))} vs {f(b.get('eff_batch_rows') or 1)} | {a['peak_vram_mib']-b['peak_vram_mib']:+,} |")
print()
w=json.load(open(P+'nsys/perwin_summary.json'))
cells=[("df2-8k/c1","DF2 8K c=1"),("df2-8k/c8","DF2 8K c=8"),("df2-8k/c16","DF2 8K c=16"),("df2-8k/c32","DF2 8K c=32"),("df2-2k/c64","DF2 2K c=64"),("plain-8k/c1","plain 8K c=1"),("plain-8k-r/c8","plain 8K c=8"),("plain-8k-c16/c16","plain 8K c=16"),("plain-8k-c32/c32","plain 8K c=32"),("plain-2k/c64","plain 2K c=64")]
keys=[("hc_fused","HC fused"),("router_bf16","router BF16"),("moe_gu","MoE GU"),("moe_down","MoE down"),("moe_swiglu_pdl","SwiGLU (PDL)"),("resident_plan","resident_plan"),("lm_head_q80","LM head Q8_0"),("gdn_rec","GDN rec"),("gdn_commit","GDN commit"),("qsa_attn","QSA attn"),("df2_wgemm","DF2 wgemm"),("df2_norm_pack","DF2 norm_pack")]
print("| cell | windows / 3 s | cycle ms (traced) | GPU busy | " + " | ".join(k[1] for k in keys) + " |")
print("|---|---:|---:|---:|" + "---:|"*len(keys))
for k,l in cells:
  d=w[k]; print(f"| {l} | {f(d['windows'],0)} | {f(d.get('cycle_ms'),2)} | {d['busy_pct']}% | " + " | ".join(f"{d[x+'_ms_per_win']:.2f} ({d[x+'_calls_per_win']:.0f})" for x,_ in keys) + " |")
