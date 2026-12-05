#!/usr/bin/env python3
"""Item #252 ABBA analysis (Lasse/Maxrio9 & Niklas Lenz/Nipale-ai). Raw per-cell deltas, no projections."""
import json, statistics, sys
from pathlib import Path
ROOT = Path("/home/lasse/qwen4-work/item252-callita-perflag-f8139c09/speed")
METRICS = ["median_stream_tok_s", "median_agg_decode_tok_s", "median_agg_tok_s"]
out = {}
for panel in sorted(p.name for p in ROOT.iterdir() if p.is_dir()):
    legs = {}
    for leg in ("A1", "B1", "B2", "A2"):
        f = ROOT / panel / leg / "receipt.json"
        if f.exists():
            legs[leg] = json.loads(f.read_text())
    if len(legs) < 4:
        out[panel] = {"incomplete": sorted(legs)}
        continue
    meta = {l: json.loads((ROOT / panel / l / "leg_done.json").read_text()) for l in legs}
    cells = {}
    conc = sorted({c["concurrency"] for c in legs["A1"]["cells"]})
    for c in conc:
        res = {}
        for m in METRICS:
            vals = {}
            for l, r in legs.items():
                xs = [x[m] for x in r["cells"] if x["concurrency"] == c and x.get("valid", True)]
                vals[l] = statistics.mean(xs)  # mean over workloads (code, structured)
            a = [vals["A1"], vals["A2"]]; b = [vals["B1"], vals["B2"]]
            ma = statistics.mean(a)
            res[m] = {
                "A1": round(vals["A1"], 2), "B1": round(vals["B1"], 2), "B2": round(vals["B2"], 2), "A2": round(vals["A2"], 2),
                "delta_pct": round(100 * (statistics.mean(b) / ma - 1), 2),
                "A_spread_pct": round(100 * (max(a) - min(a)) / ma, 2),
                "B_spread_pct": round(100 * (max(b) - min(b)) / statistics.mean(b), 2),
                "B_gt_maxA": sum(x > max(a) for x in b), "B_lt_minA": sum(x < min(a) for x in b),
            }
        if c == 1:
            mpw = {}
            for l in legs:
                rows = [r["ms_per_win"] for r in meta[l]["telemetry_rows"] if r.get("ms_per_win")]
                acc = [r["acc_pct"] for r in meta[l]["telemetry_rows"] if r.get("acc_pct") is not None]
                mpw[l] = (statistics.median(rows) if rows else None, statistics.median(acc) if acc else None)
            if all(v[0] for v in mpw.values()):
                ma = statistics.mean([mpw["A1"][0], mpw["A2"][0]]); mb = statistics.mean([mpw["B1"][0], mpw["B2"][0]])
                res["ms_per_win_c1_server_rows"] = {"A": round(ma, 3), "B": round(mb, 3), "delta_pct": round(100 * (mb / ma - 1), 2),
                                                    "acc_pct": {l: v[1] for l, v in mpw.items()}}
        cells[str(c)] = res
    out[panel] = {
        "arm": meta["B1"]["arm"], "spec": meta["B1"]["spec"], "exp_B": meta["B1"]["exp"], "exp_A": meta["A1"]["exp"],
        "board": {l: meta[l]["board"] for l in legs}, "residency": {l: meta[l]["residency"] for l in legs},
        "cells": cells,
    }
json.dump(out, sys.stdout, indent=1)
