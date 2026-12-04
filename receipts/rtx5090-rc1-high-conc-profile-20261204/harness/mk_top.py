import json, csv
P='/home/lasse/Work/projects/qwen4/qwen4-nvfp4-recipes/receipts/rtx5090-rc1-high-conc-profile-20261204/nsys/'
w=json.load(open(P+'perwin_summary.json'))
B={"1a_moe_nvfp4_gemm":"MoE","1b_router_hc_fused":"HC/router","2_gdn_linear_attn":"GDN","3_qsa_full_attn":"QSA","4_dense_proj_lm_head":"dense/head","5_dflash2_draft_verify":"DF2","6_norm_elem_copy_sync":"misc/sync"}
for cell,lab in [("df2-8k/c1","DF2 8K c=1"),("df2-8k/c8","DF2 8K c=8"),("df2-8k/c16","DF2 8K c=16"),("df2-8k/c32","DF2 8K c=32"),("plain-8k-c32/c32","plain 8K c=32"),("df2-2k/c64","DF2 2K c=64 (fully resident)"),("df2-8k/c64","DF2 8K c=64 (partial residency)")]:
  arm,c=cell.split('/'); rows=list(csv.DictReader(open(P+f'{arm}/{c}_summary_kernels.csv')))[:15]
  s=json.load(open(P+f'{arm}/{c}_summary.json')); win=w[cell].get('windows')
  print(f"\n**{lab}** — span {s['span_ms']:.0f} ms, GPU busy {s['gpu_busy_pct']}%, kernel-sum {s['kernel_sum_ms']:.0f} ms, {win or '—'} windows\n")
  print("| # | kernel | bucket | % kernel time | calls/window | avg µs | grid × block | regs | dyn SMEM B |")
  print("|---:|---|---|---:|---:|---:|---|---:|---:|")
  for i,r in enumerate(rows,1):
    cpw=f"{int(r['n'])/win:.1f}" if win else r['n']
    print(f"| {i} | `{r['name'][:40]}` | {B[r['bucket']]} | {float(r['pct_kernel_time']):.1f} | {cpw} | {float(r['avg_us']):.1f} | {r['grid']} × {r['block']} | {r['regs']} | {r['smem_dyn']} |")
