#!/usr/bin/env python3
"""Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
Internal run: summarize an nsys sqlite export -> JSON (+ top-kernel CSV): top-15 kernels, 6 buckets, GPU busy/gap, API/sync/graph stats."""
import json, re, sqlite3, sys, collections, csv
db, out = sys.argv[1], sys.argv[2]
con = sqlite3.connect(db)
S = dict(con.execute("select id,value from StringIds"))
def tables():
    return {r[0] for r in con.execute("select name from sqlite_master where type='table'")}
T = tables()
K = con.execute("select start,end,demangledName,shortName,gridX,gridY,gridZ,blockX,blockY,blockZ,registersPerThread,staticSharedMemory,dynamicSharedMemory,streamId,graphNodeId from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
EXACT = {
 # 1a routed MoE NVFP4 grouped GEMM path
 **{k: "1a_moe_nvfp4_gemm" for k in ("native_gu_multi_kernel","native_down_multi_kernel","native_gu_stream_kernel","native_down_stream_kernel","native_gu_narrow_kernel",
     "resident_plan_kernel","swiglu_q8_1_entries_pdl_kernel","native_swiglu_quantize_q8_1_kernel","combine","route_count_kernel","dm_mix_combine_kernel")},
 # 1b router + hyper-connection fused read
 **{k: "1b_router_hc_fused" for k in ("hc_fused_kernel","bf16_f32_mmvf_multi_kernel","bf16_f32_mmvf_kernel")},
 # 2 GDN / linear attention (incl. solo fused mid-chain)
 **{k: "2_gdn_linear_attn" for k in ("k_mid","rec_kernel","rec_split_seg_kernel","gdn_commit_layers_seg_kernel","gdn_commit_layers_dyn_kernel","conv2_pack_kernel","conv2_add_norm_pack_kernel","sigmoid_scale_rows_kernel")},
 # 3 QSA int8 full attention
 **{k: "3_qsa_full_attn" for k in ("attn_chunk_v2","attn_merge_v2","kv_post_kernel","q_post_kernel","block_scores_rg_kernel","select_kernel","commit_layers","block_topk_cluster_kernel")},
 # 4 dense projections + LM head
 **{k: "4_dense_proj_lm_head" for k in ("native_mmvq_multi_kernel","dense_tc_one_kernel","dense_tc_pair_kernel","qproj_half_kernel","native_q80_mma_kernel","native_small_q80_kernel",
     "native_q6_k_mmvq_kernel","top16_part_kernel","top16_rescore_kernel","q80p_mmvq_kernel")},
 # 5 DFlash2 drafter (context commit + draft + FP4 head) and tree verify
 **{k: "5_dflash2_draft_verify" for k in ("wgemm_kernel","wgemm_sliced_kernel","kernel","norm_pack_kernel","block_qk_prep_batch_kernel","kv_commit_batch_kernel","pack_vec4_kernel",
     "decode_mma_kernel","decode_merge_kernel","norm_draft_pack_kernel","candidate_tree_kernel","tree_verify_sample_kernel","compact_tree_rec_kernel","compact_tree_kv_kernel")},
}
BUCKETS = [
 ("1a_moe_nvfp4_gemm", r"gu_stream|down_stream|native_gu|native_down|resident_plan|swiglu|moe_|expert|dm_"),
 ("1b_router_hc_fused", r"hc_|router"),
 ("2_gdn_linear_attn", r"gdn|conv2|rec_kernel"),
 ("3_qsa_full_attn", r"qsa|q4_flash|attn_chunk|attn_merge|block_scores|kv_stream"),
 ("5_dflash2_draft_verify", r"dflash|df2|draft|tree|fp4_dense|wgemm"),
 ("4_dense_proj_lm_head", r"q80|mmvq|dense_tc|qproj|head|top16"),
 ("6_norm_elem_copy_sync", r".*"),
]
BRX = [(b, re.compile(rx, re.I)) for b, rx in BUCKETS]
def bucket(n, full=""):
    if n in EXACT: return EXACT[n]
    for b, rx in BRX:
        if rx.search(n + " " + full): return b
agg = collections.OrderedDict()
for s,e,dn,sn,gx,gy,gz,bx,by,bz,reg,ssm,dsm,st,gn in K:
    name = S.get(sn, "?"); full = S.get(dn, name)
    a = agg.setdefault(name, {"name": name, "demangled": full[:300], "n": 0, "ns": 0, "grid": f"{gx}x{gy}x{gz}", "block": f"{bx}x{by}x{bz}", "regs": reg, "smem_static": ssm, "smem_dyn": dsm, "bucket": bucket(name, full)})
    a["n"] += 1; a["ns"] += e - s
t0 = K[0][0]; t1 = max(k[1] for k in K); span = t1 - t0
busy = 0; cur_s = cur_e = None; gaps = []
for s, e, *_ in K:
    if cur_e is None: cur_s, cur_e = s, e; continue
    if s > cur_e:
        busy += cur_e - cur_s; gaps.append(s - cur_e); cur_s, cur_e = s, e
    else: cur_e = max(cur_e, e)
busy += cur_e - cur_s
ktot = sum(a["ns"] for a in agg.values())
top = sorted(agg.values(), key=lambda a: -a["ns"])
for a in top: a["pct_kernel_time"] = round(100 * a["ns"] / ktot, 2); a["ms"] = round(a["ns"] / 1e6, 3); a["avg_us"] = round(a["ns"] / a["n"] / 1e3, 2)
bk = collections.defaultdict(int)
for a in top: bk[a["bucket"]] += a["ns"]
api = collections.defaultdict(lambda: [0, 0, 0])
if "CUPTI_ACTIVITY_KIND_RUNTIME" in T:
    for nid, s, e in con.execute("select nameId,start,end from CUPTI_ACTIVITY_KIND_RUNTIME"):
        n = S.get(nid, "?").split("_v")[0]; x = api[n]; x[0] += 1; x[1] += e - s; x[2] = max(x[2], e - s)
gl = api.get("cudaGraphLaunch", [0])[0]
plan_n = agg.get("resident_plan_kernel", {}).get("n", 0)
gaps.sort()
def pctl(p): return round(gaps[min(len(gaps)-1, int(p*len(gaps)))] / 1e3, 2) if gaps else 0
res = {
 "span_ms": round(span/1e6, 3), "kernel_count": len(K), "kernel_sum_ms": round(ktot/1e6, 3),
 "gpu_busy_ms": round(busy/1e6, 3), "gpu_busy_pct": round(100*busy/span, 2), "idle_gap_ms": round((span-busy)/1e6, 3),
 "gap_count": len(gaps), "gap_us_p50": pctl(.5), "gap_us_p90": pctl(.9), "gap_us_p99": pctl(.99),
 "gaps_ge_100us_ms": round(sum(g for g in gaps if g >= 1e5)/1e6, 3), "gaps_lt_10us_ms": round(sum(g for g in gaps if g < 1e4)/1e6, 3),
 "graph_launches": gl, "graph_launches_per_s": round(gl/(span/1e9), 1),
 "resident_plan_calls": plan_n, "resident_plan_ms": agg.get("resident_plan_kernel", {}).get("ms", 0),
 "resident_plan_us_per_call": agg.get("resident_plan_kernel", {}).get("avg_us", 0),
 "buckets_ms": {b: round(v/1e6, 3) for b, v in sorted(bk.items())},
 "buckets_pct": {b: round(100*v/ktot, 2) for b, v in sorted(bk.items())},
 "top15": [{k: a[k] for k in ("name","bucket","n","ms","pct_kernel_time","avg_us","grid","block","regs","smem_static","smem_dyn")} for a in top[:15]],
 "api_top": sorted([{"api": n, "n": v[0], "ms": round(v[1]/1e6, 3), "max_us": round(v[2]/1e3, 1)} for n, v in api.items()], key=lambda x: -x["ms"])[:20],
}
json.dump(res, open(out + ".json", "w"), indent=1)
with open(out + "_kernels.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["name","bucket","n","ms","pct_kernel_time","avg_us","grid","block","regs","smem_static","smem_dyn","demangled"])
    for a in top: w.writerow([a[k] for k in ("name","bucket","n","ms","pct_kernel_time","avg_us","grid","block","regs","smem_static","smem_dyn","demangled")])
print(json.dumps({k: res[k] for k in ("span_ms","gpu_busy_pct","graph_launches_per_s","resident_plan_ms","buckets_pct")}))
