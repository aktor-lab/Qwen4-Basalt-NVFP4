#!/usr/bin/env python3
"""Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
Internal run same-toolchain ABBA aggregation (L = local 4e74c440, C = d77c9e3c): per cell = median over workloads of median_sum_stream_decode_tok_s (decode only)."""
import json, statistics, sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
out = {"metric": "median over workloads of median_sum_stream_decode_tok_s", "cells": [], "per_workload": []}
for mode, ctx in (("df2", 8192), ("plain", 8192)):
    rec = {a: json.loads((ROOT / "speed_st" / f"{a}-{mode}-{ctx}" / "receipt.json").read_text()) for a in ("L1", "C1", "C2", "L2")}
    res = {a: json.loads((ROOT / "speed_st" / f"{a}-{mode}-{ctx}" / "residency.json").read_text()) for a in ("L1", "C1", "C2", "L2")}
    conc = sorted({c["concurrency"] for c in rec["C1"]["cells"]})
    for c in conc:
        v = {}
        wl = {}
        for a, r in rec.items():
            cells = [x for x in r["cells"] if x["concurrency"] == c]
            assert all(x["valid"] for x in cells), (a, mode, c)
            v[a] = statistics.median(x["median_sum_stream_decode_tok_s"] for x in cells)
            for x in cells:
                wl.setdefault(x["workload"], {})[a] = x["median_sum_stream_decode_tok_s"]
        ml = (v["L1"] + v["L2"]) / 2; mc = (v["C1"] + v["C2"]) / 2
        out["cells"].append({"mode": mode, "ctx": ctx, "c": c, **{a: round(x, 2) for a, x in v.items()},
                             "C_mean_vs_L_mean_pct": round((mc / ml - 1) * 100, 2),
                             "L1_L2_spread_pct": round(abs(v["L1"] - v["L2"]) / ml * 100, 2),
                             "C1_C2_spread_pct": round(abs(v["C1"] - v["C2"]) / mc * 100, 2)})
        for w, d in wl.items():
            m = (d["L1"] + d["L2"]) / 2
            out["per_workload"].append({"mode": mode, "c": c, "workload": w, **d, "C_mean_vs_L_mean_pct": round(((d["C1"] + d["C2"]) / 2 / m - 1) * 100, 2)})
    out.setdefault("residency", {})[f"{mode}-{ctx}"] = res
(ROOT / "speed_st_summary.json").write_text(json.dumps(out, indent=2) + "\n")
for x in out["cells"]:
    print(f"{x['mode']:5} c={x['c']:<3} L1={x['L1']:8.2f} C1={x['C1']:8.2f} C2={x['C2']:8.2f} L2={x['L2']:8.2f}  C/L={x['C_mean_vs_L_mean_pct']:+.2f}%  Lspread={x['L1_L2_spread_pct']:.2f}% Cspread={x['C1_C2_spread_pct']:.2f}%")
print(json.dumps(out["residency"]))
