#!/usr/bin/env python3
"""Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
Internal run A/B/A aggregation: per cell = median over workloads of median_sum_stream_decode_tok_s (decode only)."""
import json, statistics, sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
out = {"metric": "median over workloads of median_sum_stream_decode_tok_s", "cells": [], "per_workload": []}
for mode, ctx in (("plain", 8192), ("df2", 8192)):
    rec = {a: json.loads((ROOT / "speed" / f"{a}-{mode}-{ctx}" / "receipt.json").read_text()) for a in ("A1", "B", "A2")}
    res = {a: json.loads((ROOT / "speed" / f"{a}-{mode}-{ctx}" / "residency.json").read_text()) for a in ("A1", "B", "A2")}
    conc = sorted({c["concurrency"] for c in rec["B"]["cells"]})
    for c in conc:
        v = {}
        wl = {}
        for a, r in rec.items():
            cells = [x for x in r["cells"] if x["concurrency"] == c]
            assert all(x["valid"] for x in cells), (a, mode, c)
            v[a] = statistics.median(x["median_sum_stream_decode_tok_s"] for x in cells)
            for x in cells:
                wl.setdefault(x["workload"], {})[a] = x["median_sum_stream_decode_tok_s"]
        fa = max(v["A1"], v["A2"]); ma = (v["A1"] + v["A2"]) / 2
        out["cells"].append({"mode": mode, "ctx": ctx, "c": c, **{a: round(x, 2) for a, x in v.items()},
                             "B_vs_faster_A_pct": round((v["B"] / fa - 1) * 100, 2),
                             "B_vs_mean_A_pct": round((v["B"] / ma - 1) * 100, 2),
                             "A1_A2_spread_pct": round(abs(v["A1"] - v["A2"]) / ma * 100, 2)})
        for w, d in wl.items():
            m = (d["A1"] + d["A2"]) / 2
            out["per_workload"].append({"mode": mode, "c": c, "workload": w, **d, "B_vs_mean_A_pct": round((d["B"] / m - 1) * 100, 2),
                                        "A1_A2_spread_pct": round(abs(d["A1"] - d["A2"]) / m * 100, 2)})
    out.setdefault("residency", {})[f"{mode}-{ctx}"] = res
(ROOT / "speed_summary.json").write_text(json.dumps(out, indent=2) + "\n")
for x in out["cells"]:
    print(f"{x['mode']:5} c={x['c']:<3} A1={x['A1']:8.2f} B={x['B']:8.2f} A2={x['A2']:8.2f}  B/fastA={x['B_vs_faster_A_pct']:+.2f}%  B/meanA={x['B_vs_mean_A_pct']:+.2f}%  spread={x['A1_A2_spread_pct']:.2f}%")
print(json.dumps(out["residency"]))
