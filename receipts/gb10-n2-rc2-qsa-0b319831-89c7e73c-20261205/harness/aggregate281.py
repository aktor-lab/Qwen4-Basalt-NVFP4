#!/usr/bin/env python3
"""Internal run ABBA aggregate: per-workload (prose/code/conv/structured) x c=1/4/8, per-stream decode and E2E
aggregate tok/s, A1/B1/B2/A2 with A-drift bracket. Lasse (Maxrio9) & Niklas Lenz (Nipale-ai)."""
import json, statistics, sys
from pathlib import Path

aba, out_sum, out_perf = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
ARMS = {"A1": "A1_parent", "B1": "B1_cand", "B2": "B2_cand", "A2": "A2_parent"}
METRICS = {"stream": "median_stream_tok_s", "e2e_agg": "median_agg_tok_s", "agg_decode": "median_agg_decode_tok_s"}
cells = {}
for arm, d in ARMS.items():
    r = json.loads((aba / d / "receipt.json").read_text())
    for c in r["cells"]:
        cells[(arm, c["workload"], int(c["concurrency"]))] = c
wls = sorted({k[1] for k in cells}, key=lambda w: ["prose", "code", "conv", "structured"].index(w) if w in ["prose", "code", "conv", "structured"] else 9)
concs = sorted({k[2] for k in cells})
table = {}
for wl in wls:
    for c in concs:
        row = {}
        for mk, key in METRICS.items():
            v = {arm: cells.get((arm, wl, c), {}).get(key) for arm in ARMS}
            if any(x is None for x in v.values()):
                row[mk] = {"arms": v, "missing": True}; continue
            a = [v["A1"], v["A2"]]; b = [v["B1"], v["B2"]]
            am, bm = statistics.mean(a), statistics.mean(b)
            sep = "above" if min(b) > max(a) else ("below" if max(b) < min(a) else "no")
            row[mk] = {"arms": v, "A_mean": round(am, 3), "B_mean": round(bm, 3),
                       "delta_pct": round(100 * (bm - am) / am, 2), "A_spread_pct": round(100 * abs(a[0] - a[1]) / am, 2),
                       "B_spread_pct": round(100 * abs(b[0] - b[1]) / bm, 2), "separated": sep}
        row["prompt_tokens"] = {arm: cells.get((arm, wl, c), {}).get("median_prompt_tokens") for arm in ARMS}
        table[f"{wl}_c{c}"] = row
regressions = [k for k, r in table.items() for mk in ("stream", "e2e_agg")
               if not r[mk].get("missing") and r[mk]["separated"] == "below" and r[mk]["delta_pct"] < -2.0]
prim = [w for w in ("prose", "code", "conv") if w in wls]
def mean_metric(side, mk, c):
    return round(statistics.mean(table[f"{w}_c{c}"][mk][f"{side}_mean"] for w in prim), 3)
summary = {"workloads": wls, "concurrency": concs, "cells": table,
           "separated_regressions_gt2pct": regressions,
           "primary_mean": {f"c{c}": {mk: {"A": mean_metric("A", mk, c), "B": mean_metric("B", mk, c)} for mk in ("stream", "e2e_agg")} for c in concs}}
out_sum.write_text(json.dumps(summary, indent=1) + "\n")
perf = {"8k_c1_tok_s": mean_metric("B", "stream", 1), "8k_c8_tok_s": mean_metric("B", "e2e_agg", 8),
        "base_8k_c1_tok_s": mean_metric("A", "stream", 1), "base_8k_c8_tok_s": mean_metric("A", "e2e_agg", 8),
        "note": "c1 = mean over prose/code/conv of per-stream decode; c8 = mean over prose/code/conv of E2E aggregate; A = mean(A1,A2), B = mean(B1,B2)"}
out_perf.write_text(json.dumps(perf) + "\n")
for k, r in table.items():
    print(k, "stream", r["stream"].get("arms"), r["stream"].get("delta_pct"), r["stream"].get("separated"),
          "| e2e", r["e2e_agg"].get("delta_pct"), r["e2e_agg"].get("separated"))
print("SEPARATED_REGRESSIONS", regressions)
