#!/usr/bin/env python3
"""Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
Item #103 cold ABBA aggregation (base 1a4c7f07 = B1/B2, RC 4e74c440 = C1/C2) -> speed/item103_summary.json.
cold = rep 0 of each cell, warm-steady = mean of reps 1..2; server telemetry gives acceptance, dl (kept tokens/window),
ms/window and passes/s per concurrency block; board.csv gives peak VRAM / min free VRAM / power limit."""
import json, re, statistics as st
from pathlib import Path

H = Path("./qwen4-basalt/qwen4-basalt/item103-rc1-4e74c440/speed")
TOTAL_MIB = 32623
ARMS = ("B1", "C1", "C2", "B2")
DONE = re.compile(r"done\s+pp=(\d+)/\d+c\s+([\d.]+)s\s+(\d+)t/s\s+tg=(\d+)\s+([\d.]+)t/s(?:\s+acc=(\d+)%\s+dl=([\d.]+))?")
FALLBACK = re.compile(r"fallback|falls back|warning|error|spill|CPU miss", re.I)


def mean(x):
    x = [v for v in x if v is not None]
    return round(st.mean(x), 3) if x else None


def pct(b, c):
    return round((c / b - 1) * 100, 2) if b and c else None


def leg(arm):
    d = H / arm
    r = json.loads((d / "receipt.json").read_text())
    log = (d / "server.log").read_text()
    board = [l.split(",") for l in (d / "board.csv").read_text().splitlines() if l.count(",") >= 7]
    used = [int(b[1]) for b in board]
    pl = sorted({b[6].strip() for b in board})
    free_loaded = re.findall(r"(\d+) MiB of VRAM free with everything loaded", log)
    fb = sorted({re.sub(r"\d+(\.\d+)?", "N", l.strip())[:160] for l in log.splitlines() if FALLBACK.search(l)})
    return {"cells": r["cells"], "done": DONE.findall(log), "peak_vram_mib": max(used), "min_free_vram_mib": TOTAL_MIB - max(used),
            "free_after_load_mib": int(free_loaded[0]) if free_loaded else None, "power_limit_w": pl, "fallback_lines": fb}


def agg4(per, key):
    b = mean([per["B1"][key], per["B2"][key]]); c = mean([per["C1"][key], per["C2"][key]])
    return {"B1": per["B1"][key], "C1": per["C1"][key], "C2": per["C2"][key], "B2": per["B2"][key],
            "baseline": b, "rc": c, "delta_pct": pct(b, c)}


S = {"legs": {}, "decode": {}, "prefill": {}}
L = {}
for kind in ("dec", "pf"):
    for a in ARMS:
        if (H / f"{kind}-{a}" / "receipt.json").exists():
            L[f"{kind}-{a}"] = leg(f"{kind}-{a}")
            S["legs"][f"{kind}-{a}"] = {k: v for k, v in L[f"{kind}-{a}"].items() if k not in ("cells", "done")}

if all(f"dec-{a}" in L for a in ARMS):
    for conc in (1, 4, 8):
        per = {}
        for a in ARMS:
            cells = [c for c in L[f"dec-{a}"]["cells"] if c["concurrency"] == conc]
            p = {}
            for k in ("median_stream_tok_s", "median_agg_tok_s", "median_agg_decode_tok_s", "median_ttft_s", "median_prefill_tok_s"):
                p[k] = mean([c[k] for c in cells])
            p["cold_agg_tok_s"] = mean([c["reps"]["agg_tok_s"][0] for c in cells])
            p["warm_agg_tok_s"] = mean([st.mean(c["reps"]["agg_tok_s"][1:]) for c in cells])
            p["cold_agg_decode_tok_s"] = mean([c["reps"]["agg_decode_tok_s"][0] for c in cells])
            p["warm_agg_decode_tok_s"] = mean([st.mean(c["reps"]["agg_decode_tok_s"][1:]) for c in cells])
            p["cold_stream_tok_s"] = mean([c["reps"]["stream_tok_s"][0] for c in cells])
            p["warm_stream_tok_s"] = mean([st.mean(c["reps"]["stream_tok_s"][1:]) for c in cells])
            p["cold_ttft_s"] = mean([c["reps"]["ttft_s"][0] for c in cells])
            p["warm_ttft_s"] = mean([st.mean(c["reps"]["ttft_s"][1:]) for c in cells])
            # server telemetry: tg=400 requests in order; per workload 3 (c=1) + 12 (c=4) + 24 (c=8)
            rows = [x for x in L[f"dec-{a}"]["done"] if x[3] == "400"]
            blocks = {1: (0, 3), 4: (3, 15), 8: (15, 39)}
            lo, hi = blocks[conc]
            sel = [r for w in range(len(rows) // 39) for r in rows[w * 39 + lo: w * 39 + hi]]
            p["n_requests"] = len(sel)
            p["acceptance_pct"] = mean([int(r[5]) for r in sel if r[5]])
            p["kept_tokens_per_window"] = mean([float(r[6]) for r in sel if r[6]])
            p["server_stream_tok_s"] = mean([float(r[4]) for r in sel])
            if p["kept_tokens_per_window"] and p["server_stream_tok_s"]:
                p["passes_s_per_stream"] = round(p["server_stream_tok_s"] / p["kept_tokens_per_window"], 2)
                p["ms_per_window"] = round(1000 * p["kept_tokens_per_window"] / p["server_stream_tok_s"], 3)
            per[a] = p
        S["decode"][str(conc)] = {k: agg4(per, k) for k in per["B1"]}

if all(f"pf-{a}" in L for a in ARMS):
    for ctx in (32768, 131072):
        per = {}
        for a in ARMS:
            cells = [c for c in L[f"pf-{a}"]["cells"] if c["ctx"] == ctx]
            lo, hi = ctx * 0.97, ctx * 1.03
            pp = [int(x[2]) for x in L[f"pf-{a}"]["done"] if lo <= int(x[0]) <= hi]
            per[a] = {"ttft_s": mean([c["median_ttft_s"] for c in cells]),
                      "wall_prompt_per_ttft_tok_s": mean([c["median_prefill_tok_s"] for c in cells]),
                      "cold_ttft_s": mean([c["reps"]["ttft_s"][0] for c in cells]),
                      "warm_ttft_s": mean([st.mean(c["reps"]["ttft_s"][1:]) for c in cells]),
                      "engine_pp_tok_s": round(st.median(pp), 1) if pp else None, "engine_pp_n": len(pp),
                      "prompt_tokens": [c["median_prompt_tokens"] for c in cells]}
        S["prefill"][str(ctx)] = {k: agg4(per, k) for k in per["B1"] if k not in ("prompt_tokens",)}
        S["prefill"][str(ctx)]["prompt_tokens"] = {a: per[a]["prompt_tokens"] for a in ARMS}

(H / "item103_summary.json").write_text(json.dumps(S, indent=1) + "\n")
for c, v in S["decode"].items():
    for k in ("median_agg_tok_s", "cold_agg_tok_s", "warm_agg_tok_s", "median_stream_tok_s", "warm_stream_tok_s", "median_agg_decode_tok_s",
              "median_ttft_s", "acceptance_pct", "kept_tokens_per_window", "ms_per_window", "passes_s_per_stream"):
        x = v[k]; print(f"DEC c={c} {k:26s} B1={x['B1']} C1={x['C1']} C2={x['C2']} B2={x['B2']} base={x['baseline']} rc={x['rc']} d={x['delta_pct']}%")
for ctx, v in S["prefill"].items():
    for k in ("engine_pp_tok_s", "ttft_s", "cold_ttft_s", "warm_ttft_s", "wall_prompt_per_ttft_tok_s"):
        x = v[k]; print(f"PF {ctx} {k:26s} B1={x['B1']} C1={x['C1']} C2={x['C2']} B2={x['B2']} base={x['baseline']} rc={x['rc']} d={x['delta_pct']}%")
    print("PF", ctx, "prompt_tokens", v["prompt_tokens"])
for a, v in S["legs"].items():
    print(a, v["peak_vram_mib"], v["min_free_vram_mib"], v["free_after_load_mib"], v["power_limit_w"], len(v["fallback_lines"]))
