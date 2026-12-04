#!/usr/bin/env python3
"""Item #102: nsys (--cuda-graph-trace=node) kernel profiling at c=1, 8, 16, 32, 64 on PRO 6000.
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""
import json, os, pathlib, re, sqlite3, subprocess as sp, time
from collections import defaultdict
from datetime import datetime, timezone

OUT = pathlib.Path("/scratch/work/item102-pro6000-high-conc-profile/nsys")
OUT.mkdir(parents=True, exist_ok=True)

NSYS = "/opt/nvidia/nsight-systems/2025.5.2/bin/nsys"
BIN_RC1 = "/scratch/cas/72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a/basalt"
MODEL = "/scratch/models/jesdga--Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt"
DFLASH2 = "/data/hf/RadixArk--Qwen4-35B-A3B-Dflash2"
PROFILE = "/scratch/work/optbot84/src/data/profiles/qwen4exp-40x256.prof"
FIXTURES = pathlib.Path("/scratch/work/lane1-pro6000/fixtures")
EXP_FIXED = "a3b_down_stream_min=65,df2_max_t=8"

ENV = os.environ.copy()
ENV["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
ENV["CUDA_VISIBLE_DEVICES"] = "0"

def wait_gpu_idle():
    for _ in range(120):
        out = sp.check_output(
            ["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            text=True, env=ENV
        ).strip()
        if not out:
            return
        time.sleep(0.5)
    raise RuntimeError(f"GPU 0 busy: {out}")

def short_kname(name: str) -> str:
    s = name.strip()
    m = re.match(r"^(?:void\s+)?([^(<]+)(<[^>]{1,60}>)?", s)
    if m:
        base = m.group(1).strip()
        tmpl = m.group(2) or ""
        if len(base) > 72:
            base = base[-72:]
        return (base + tmpl)[:96]
    return s[:96]

def classify_kernel(name: str) -> str:
    n = name.lower()
    if any(k in n for k in ["dflash", "draft", "spec_", "verify_draft", "df2", "mtp_"]):
        return "DFlash2 Draft/Verify"
    if any(k in n for k in ["moe", "expert", "router", "topk_router", "nvfp4_grouped", "grouped_mma", "a3b_down", "a3b_up", "a3b_gate", "silu_mul_quant", "fp4_gemv_moe", "scatter", "gather_moe", "plan_moe", "resident_plan"]):
        return "MoE NVFP4 GEMM & Routing"
    if any(k in n for k in ["gdn", "deltanet", "conv1d", "l2norm", "recurrent", "gated_delta"]):
        return "GDN (Gated DeltaNet)"
    if any(k in n for k in ["qsa", "block_score", "kv_stream", "kv_append", "kv_q8", "flash_attn", "decode_attn", "topk_select", "select_blocks", "index_key", "rope_qsa", "attn_merge", "attn_chunk"]):
        return "QSA Attention & Indexer"
    if any(k in n for k in ["vhead", "lm_head", "vocab", "logit", "argmax", "sample", "q80p_mmvq", "q80_vhead"]):
        return "LM Head / Logits / Sampling"
    if any(k in n for k in ["hc_", "hyper", "rmsnorm", "rms_norm", "layernorm", "residual", "add_norm", "rope"]):
        return "HC / Norms / RoPE"
    if any(k in n for k in ["nvfp4", "fp4_", "gemv", "gemm", "mmvq", "cutlass", "cublas", "matmul", "dense", "qkv", "oproj", "shared"]):
        return "Dense / Shared GEMM"
    return "Other / Utility"

def merge_intervals_ns(intervals):
    if not intervals:
        return 0
    intervals.sort()
    total = 0
    cs, ce = intervals[0]
    for s, e in intervals[1:]:
        if s <= ce:
            if e > ce:
                ce = e
        else:
            total += ce - cs
            cs, ce = s, e
    total += ce - cs
    return total

def analyze_sqlite(sqlite_path: pathlib.Path, win_start_ns: int, win_end_ns: int, total_tokens: int):
    con = sqlite3.connect(str(sqlite_path))
    cur = con.cursor()
    smap = dict(cur.execute("SELECT id, value FROM StringIds").fetchall())
    cols = [r[1] for r in cur.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)").fetchall()]
    name_col = "demangledName" if "demangledName" in cols else "shortName"

    rows = cur.execute(
        f"SELECT start, end, {name_col} FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE end >= ? AND start <= ? ORDER BY start",
        (win_start_ns, win_end_ns)
    ).fetchall()

    all_bounds = cur.execute("SELECT MIN(start), MAX(end), COUNT(*) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()
    if not rows and all_bounds[2] > 0:
        span = all_bounds[1] - all_bounds[0]
        win_start_ns = all_bounds[0] + int(span * 0.6)
        win_end_ns = all_bounds[1]
        rows = cur.execute(
            f"SELECT start, end, {name_col} FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE end >= ? AND start <= ? ORDER BY start",
            (win_start_ns, win_end_ns)
        ).fetchall()

    k_stats = defaultdict(lambda: {"count": 0, "total_ns": 0})
    cat_ns = defaultdict(int)
    cat_count = defaultdict(int)
    intervals = []
    sum_kernel_ns = 0

    for s, e, nid in rows:
        cs = max(s, win_start_ns)
        ce = min(e, win_end_ns)
        dur = max(0, ce - cs)
        if dur == 0:
            continue
        kname = smap.get(nid, f"id_{nid}")
        k_stats[kname]["count"] += 1
        k_stats[kname]["total_ns"] += dur
        cat = classify_kernel(kname)
        cat_ns[cat] += dur
        cat_count[cat] += 1
        intervals.append((cs, ce))
        sum_kernel_ns += dur

    wall_ns = max(1, win_end_ns - win_start_ns)
    gpu_busy_ns = merge_intervals_ns(intervals)
    gpu_gap_ns = max(0, wall_ns - gpu_busy_ns)

    api_stats = defaultdict(lambda: {"count": 0, "total_ns": 0})
    try:
        api_rows = cur.execute(
            "SELECT start, end, nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE end >= ? AND start <= ?",
            (win_start_ns, win_end_ns)
        ).fetchall()
        for s, e, nid in api_rows:
            dur = max(0, min(e, win_end_ns) - max(s, win_start_ns))
            aname = smap.get(nid, f"api_{nid}")
            api_stats[aname]["count"] += 1
            api_stats[aname]["total_ns"] += dur
    except Exception:
        pass

    con.close()

    top15 = sorted(k_stats.items(), key=lambda kv: kv[1]["total_ns"], reverse=True)[:15]
    top15_out = []
    for kname, st in top15:
        ms = st["total_ns"] / 1e6
        top15_out.append({
            "kernel": short_kname(kname),
            "full_name": kname,
            "category": classify_kernel(kname),
            "instances": st["count"],
            "total_ms": round(ms, 3),
            "avg_us": round((st["total_ns"] / st["count"]) / 1e3, 2),
            "pct_gpu_time": round(100.0 * st["total_ns"] / max(1, sum_kernel_ns), 2),
            "pct_wall_time": round(100.0 * st["total_ns"] / wall_ns, 2),
        })

    cats_out = {}
    for cat, ns in sorted(cat_ns.items(), key=lambda kv: kv[1], reverse=True):
        cats_out[cat] = {
            "total_ms": round(ns / 1e6, 3),
            "instances": cat_count[cat],
            "pct_gpu_time": round(100.0 * ns / max(1, sum_kernel_ns), 2),
            "pct_wall_time": round(100.0 * ns / wall_ns, 2),
        }

    top_api = sorted(api_stats.items(), key=lambda kv: kv[1]["total_ns"], reverse=True)[:10]
    api_out = [
        {
            "api": aname,
            "calls": st["count"],
            "total_ms": round(st["total_ns"] / 1e6, 3),
            "avg_us": round((st["total_ns"] / st["count"]) / 1e3, 2),
        }
        for aname, st in top_api
    ]

    return {
        "decode_wall_ms": round(wall_ns / 1e6, 2),
        "gpu_busy_ms": round(gpu_busy_ns / 1e6, 2),
        "gpu_gap_ms": round(gpu_gap_ns / 1e6, 2),
        "gpu_busy_pct": round(100.0 * gpu_busy_ns / wall_ns, 2),
        "gpu_gap_pct": round(100.0 * gpu_gap_ns / wall_ns, 2),
        "sum_kernel_ms": round(sum_kernel_ns / 1e6, 2),
        "kernel_overlap_ratio": round(sum_kernel_ns / max(1, gpu_busy_ns), 3),
        "total_kernel_instances": sum(v["count"] for v in k_stats.values()),
        "decode_tokens_in_window": total_tokens,
        "window_decode_tok_s": round(total_tokens / (wall_ns / 1e9), 2) if wall_ns > 0 else 0.0,
        "categories": cats_out,
        "top15_kernels": top15_out,
        "top10_cuda_api": api_out,
    }

def profile_cell(tag: str, c: int, spec_mode: str, gen_tokens: int = 48):
    wait_gpu_idle()
    cell_dir = OUT / tag
    cell_dir.mkdir(parents=True, exist_ok=True)
    rep_prefix = cell_dir / "trace"
    rep_file = cell_dir / "trace.nsys-rep"
    sqlite_file = cell_dir / "trace.sqlite"
    eng_log = cell_dir / "engine.log"

    fixture_names = ["8192-code", "8192-prose", "8192-structured"]
    fixtures = [(FIXTURES / f"{n}.ids").read_text().strip() for n in fixture_names]

    cmd = [
        NSYS, "profile",
        "--trace=cuda,nvtx",
        "--cuda-graph-trace=node",
        "--stats=false",
        "--force-overwrite=true",
        "-o", str(rep_prefix),
        BIN_RC1, "--serve",
        "--model", MODEL,
        "--max-running", str(max(c, 8)),
        "--max-context", "16384",
        "--kv", "int8",
        "--ple-io", "direct",
        "--expert-cache", "10240",
        "--expert-profile", PROFILE,
        "--resident-experts",
        "--adapt-swaps", "0",
        "--peer-adapt-swaps", "0",
        "--prompt-cache", "0",
        "--suffix-draft", "0",
        "--ram-reserve-mib", "4096",
        "--vram-reserve-mib", "6200",
        "--pool-workers", "4",
        "--prefill-cpu-share", "0",
        "--decode-timing",
        "--exp", EXP_FIXED,
    ]
    if spec_mode == "dflash2":
        cmd += ["--spec", "8", "--dflash2", DFLASH2]
    else:
        cmd += ["--spec", "0"]

    print(f"=== [nsys] Profiling {tag} (c={c}, spec={spec_mode}, gen={gen_tokens}) ===", flush=True)
    t_proc_start = time.monotonic_ns()
    proc = sp.Popen(cmd, stdin=sp.PIPE, stdout=sp.PIPE, stderr=eng_log.open("w"), bufsize=1, text=True, env=ENV)

    def rline():
        s = proc.stdout.readline()
        if not s:
            raise RuntimeError(f"engine exited early in {tag}:\n" + eng_log.read_text()[-1500:])
        return s.strip().split()

    def send(s):
        proc.stdin.write(s + "\n")
        proc.stdin.flush()

    admitted = 0
    finished = 0
    t_decode_start = None
    t_decode_end = None
    tokens_in_window = 0

    try:
        while rline()[:1] != ["READY"]:
            pass
        for slot in range(c):
            hold = " more=1" if slot < c - 1 else ""
            send(f"BGEN {slot} {gen_tokens} temperature=0 seed=42{hold} {fixtures[slot % len(fixtures)]}")
        while finished < c:
            t = rline()
            if not t:
                continue
            if t[0] == "BADM":
                admitted += 1
                if admitted == c:
                    t_decode_start = time.monotonic_ns()
            elif t[0] == "BT":
                if t_decode_start is not None and t_decode_end is None:
                    tokens_in_window += len(t) - 2
            elif t[0] == "BDONE":
                if t_decode_end is None:
                    t_decode_end = time.monotonic_ns()
                finished += 1
        send("QUIT")
        proc.wait(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        wait_gpu_idle()

    sp.run([NSYS, "export", "--type=sqlite", "--force-overwrite=true", "-o", str(sqlite_file), str(rep_file)], check=True, env=ENV)
    kern_sum = sp.check_output([NSYS, "stats", "--report", "cuda_gpu_kern_sum", "--force-export=true", str(rep_file)], text=True, env=ENV)
    api_sum = sp.check_output([NSYS, "stats", "--report", "cuda_api_sum", "--force-export=true", str(rep_file)], text=True, env=ENV)
    (cell_dir / "cuda_gpu_kern_sum.txt").write_text(kern_sum)
    (cell_dir / "cuda_api_sum.txt").write_text(api_sum)

    win_s = max(0, (t_decode_start - t_proc_start) + 50_000_000) if t_decode_start else 0
    win_e = max(win_s + 1, (t_decode_end - t_proc_start)) if t_decode_end else win_s + 1

    analysis = analyze_sqlite(sqlite_file, win_s, win_e, tokens_in_window)
    log_txt = eng_log.read_text()
    draft_m = re.findall(r"drafts accepted (\d+) of (\d+)", log_txt)
    acc_tot = sum(int(a) for a, _ in draft_m)
    prop_tot = sum(int(b) for _, b in draft_m)
    rg = re.findall(r"basalt batch: round groups:\s*(.+)", log_txt)
    analysis["tag"] = tag
    analysis["c"] = c
    analysis["spec_mode"] = spec_mode
    analysis["drafts_accepted"] = acc_tot
    analysis["drafts_proposed"] = prop_tot
    analysis["round_groups"] = rg[-3:] if rg else []

    (cell_dir / "decode_profile.json").write_text(json.dumps(analysis, indent=2))
    top1 = analysis["top15_kernels"][0]["kernel"] if analysis["top15_kernels"] else "none"
    print(
        f"  [{tag}] decode_wall={analysis['decode_wall_ms']}ms | "
        f"gpu_busy={analysis['gpu_busy_ms']}ms ({analysis['gpu_busy_pct']}%) | "
        f"gap={analysis['gpu_gap_ms']}ms ({analysis['gpu_gap_pct']}%) | "
        f"tok/s={analysis['window_decode_tok_s']} | top1={top1}",
        flush=True
    )
    return analysis

def main():
    t0 = time.time()
    results = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "gpu": "NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB, sm_120)",
        "commit": "4e74c440c1feafe52050b5a7c81c3d1e988e2bcc",
        "cells": {},
    }
    plan = [
        ("df2_c1", 1, "dflash2", 64),
        ("df2_c8", 8, "dflash2", 64),
        ("df2_c16", 16, "dflash2", 64),
        ("df2_c32", 32, "dflash2", 48),
        ("df2_c64", 64, "dflash2", 48),
        ("plain_c64", 64, "plain", 48),
    ]
    for tag, c, mode, gen_tok in plan:
        results["cells"][tag] = profile_cell(tag, c, mode, gen_tok)
        (OUT / "nsys_summary.json").write_text(json.dumps(results, indent=2))
    results["total_wall_s"] = round(time.time() - t0, 1)
    (OUT / "nsys_summary.json").write_text(json.dumps(results, indent=2))
    print(f"\nALL NSYS PROFILES DONE in {results['total_wall_s']}s", flush=True)

if __name__ == "__main__":
    main()
