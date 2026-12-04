#!/usr/bin/env python3
"""Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
Item #98: per-target-window kernel ms from nsys summaries (windows = resident MoE GU launches / 40 layers)."""
import csv, json, glob, os
H = "/home/lasse/qwen4-work/item98-profile/nsys"
KEY = {"hc_fused": ["hc_fused_kernel"], "router_bf16": ["bf16_f32_mmvf_multi_kernel", "bf16_f32_mmvf_kernel"],
       "moe_gu": ["native_gu_stream_kernel", "native_gu_multi_kernel", "native_gu_narrow_kernel"],
       "moe_down": ["native_down_stream_kernel", "native_down_multi_kernel"],
       "moe_swiglu_pdl": ["swiglu_q8_1_entries_pdl_kernel", "native_swiglu_quantize_q8_1_kernel"],
       "resident_plan": ["resident_plan_kernel"], "lm_head_q80": ["native_q80_mma_kernel", "native_small_q80_kernel"],
       "gdn_commit": ["gdn_commit_layers_seg_kernel", "gdn_commit_layers_dyn_kernel"], "gdn_rec": ["rec_split_seg_kernel", "rec_kernel"],
       "qsa_attn": ["attn_chunk_v2", "attn_merge_v2"], "df2_wgemm": ["wgemm_kernel", "wgemm_sliced_kernel"], "df2_norm_pack": ["norm_pack_kernel"],
       "df2_fp4": ["kernel"], "wait_flag_host": ["wait_flag_ge_kernel"]}
out = {}
for f in sorted(glob.glob(f"{H}/*/c*_summary.json")):
    arm = f.split("/")[-2]; c = int(os.path.basename(f)[1:].split("_")[0])
    s = json.load(open(f)); rows = {r["name"]: r for r in csv.DictReader(open(f.replace(".json", "_kernels.csv")))}
    gu = int(rows["resident_plan_kernel"]["n"]) if "resident_plan_kernel" in rows else 0
    win = gu / 40 if gu else None  # resident_plan: one launch per MoE layer per target window
    lm = sum(int(rows[n]["n"]) for n in ("native_q80_mma_kernel",) if n in rows)
    wsrc = "resident_plan/40"
    if win and lm / win > 8.5:   # >64 rows impossible: plan not launched every layer; LM head runs ceil(rows/8) <= 8 per window
        win = lm / 8; wsrc = "lm_head_q80/8"
    d = {"span_ms": s["span_ms"], "windows": round(win, 1) if win else None, "busy_pct": s["gpu_busy_pct"], "window_source": None, "gaps_ge_100us_ms": s["gaps_ge_100us_ms"],
         "graph_inst": next((a["n"] for a in s["api_top"] if a["api"].startswith("cudaGraphInstantiate")), 0),
         "graph_inst_ms": next((a["ms"] for a in s["api_top"] if a["api"].startswith("cudaGraphInstantiate")), 0),
         "graph_exec_destroy": next((a["n"] for a in s["api_top"] if a["api"] == "cudaGraphExecDestroy"), 0),
         "stream_sync_n": next((a["n"] for a in s["api_top"] if a["api"] == "cudaStreamSynchronize"), 0)}
    if win:
        d["window_source"] = wsrc
        d["cycle_ms"] = round(s["span_ms"] / win, 3)
        for k, names in KEY.items():
            ms = sum(float(rows[n]["ms"]) for n in names if n in rows); n = sum(int(rows[x]["n"]) for x in names if x in rows)
            d[k + "_ms_per_win"] = round(ms / win, 3); d[k + "_calls_per_win"] = round(n / win, 1)
    out[f"{arm}/c{c}"] = d
json.dump(out, open(f"{H}/perwin_summary.json", "w"), indent=1)
for k, d in out.items():
    print(k, {x: d.get(x) for x in ("windows", "cycle_ms", "busy_pct", "hc_fused_ms_per_win", "hc_fused_calls_per_win", "moe_gu_ms_per_win", "moe_down_ms_per_win", "moe_swiglu_pdl_ms_per_win", "resident_plan_ms_per_win", "lm_head_q80_ms_per_win", "lm_head_q80_calls_per_win", "gdn_commit_ms_per_win", "gdn_rec_ms_per_win", "qsa_attn_ms_per_win", "df2_wgemm_ms_per_win", "df2_norm_pack_ms_per_win", "df2_fp4_ms_per_win", "graph_inst", "graph_exec_destroy")})
