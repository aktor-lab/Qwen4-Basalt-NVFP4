#!/usr/bin/env python3
"""Item #282 per-workload ABBA analysis (Lasse/Maxrio9 & Niklas Lenz/Nipale-ai). Raw per-cell deltas, no projections.
Gate (card sm120-df2-c4-cap16-sm-gated-default-5090): REJECT if prose or conv regresses >1% at any c vs A
on stream or E2E aggregate tok/s (mean of B1,B2 vs mean of A1,A2)."""
import json, statistics, sys
from pathlib import Path
ROOT = Path("/home/lasse/qwen4-work/item282-cap16-highc-736b4dec/speed")
METRICS = ["median_stream_tok_s", "median_agg_tok_s", "median_agg_decode_tok_s", "median_ttft_s"]
GATED_WL = ("prose", "conv")
GATED_METRICS = ("median_stream_tok_s", "median_agg_tok_s")
LIMIT = -1.0
out = {"gate": {"rule": "reject if prose|conv stream or E2E agg delta < -1.0% at any c", "violations": []}, "panels": {}}
for panel in sorted(p.name for p in ROOT.iterdir() if p.is_dir()):
    legs = {}
    for leg in ("A1", "B1", "B2", "A2"):
        f = ROOT / panel / leg / "receipt.json"
        if f.exists():
            legs[leg] = json.loads(f.read_text())
    if len(legs) < 4:
        out["panels"][panel] = {"incomplete": sorted(legs)}
        out["gate"]["violations"].append(f"{panel}: incomplete legs {sorted(legs)}")
        continue
    meta = {l: json.loads((ROOT / panel / l / "leg_done.json").read_text()) for l in legs}
    cells = {}
    wls = sorted({c["workload"] for c in legs["A1"]["cells"]})
    conc = sorted({c["concurrency"] for c in legs["A1"]["cells"]})
    for wl in wls:
        for c in conc:
            res = {}
            flags = {}
            for m in METRICS:
                vals = {}
                for l, r in legs.items():
                    cs = [x for x in r["cells"] if x["concurrency"] == c and x["workload"] == wl]
                    vals[l] = cs[0][m] if cs else None
                    if cs and not cs[0].get("valid", True):
                        flags.setdefault(l, cs[0].get("prompt_token_drift_pct"))
                if any(v is None for v in vals.values()):
                    res[m] = {"invalid": {l: v for l, v in vals.items()}}
                    if wl in GATED_WL and m in GATED_METRICS:
                        out["gate"]["violations"].append(f"{wl} c={c} {m}: invalid cell")
                    continue
                a = [vals["A1"], vals["A2"]]; b = [vals["B1"], vals["B2"]]
                ma, mb = statistics.mean(a), statistics.mean(b)
                d = round(100 * (mb / ma - 1), 2)
                res[m] = {
                    "A1": round(vals["A1"], 3), "B1": round(vals["B1"], 3), "B2": round(vals["B2"], 3), "A2": round(vals["A2"], 3),
                    "A_mean": round(ma, 3), "B_mean": round(mb, 3), "delta_pct": d,
                    "A_spread_pct": round(100 * (max(a) - min(a)) / ma, 2),
                    "B_spread_pct": round(100 * (max(b) - min(b)) / mb, 2),
                    "B_gt_maxA": sum(x > max(a) for x in b), "B_lt_minA": sum(x < min(a) for x in b),
                }
                if wl in GATED_WL and m in GATED_METRICS and d < LIMIT:
                    out["gate"]["violations"].append(f"{wl} c={c} {m}: {d}%")
            if flags:
                # speed_receipt marks prompt drift >1% invalid; accepted only when drift is identical on all 4 legs (same prompt on A and B)
                same = len(set(flags.values())) == 1 and len(flags) == 4
                res["drift_flag"] = {"legs": flags, "identical_on_all_legs": same}
                if not same:
                    out["gate"]["violations"].append(f"{wl} c={c}: invalid cell with non-identical drift {flags}")
            cells[f"{wl}|c{c}"] = res
    out["panels"][panel] = {
        "arm": meta["B1"]["arm"], "spec": meta["B1"]["spec"], "exp_B": meta["B1"]["exp"], "exp_A": meta["A1"]["exp"],
        "max_running": meta["A1"]["max_running"],
        "board": {l: meta[l]["board"] for l in legs}, "residency": {l: meta[l]["residency"] for l in legs},
        "cells": cells,
    }
    res_sig = {(meta[l]["residency"]["min_expert_cache_slots"], meta[l]["residency"]["max_expert_cache_slots"]) for l in legs}
    out["panels"][panel]["residency_note"] = ("max-running 64 elastic KV: expert cache min/max slots identical on all legs "
                                              f"{sorted(res_sig)} (A and B equally affected)" if len(res_sig) == 1 else f"MISMATCH {sorted(res_sig)}")
    if len(res_sig) != 1:
        out["gate"]["violations"].append(f"{panel}: expert residency differs across legs {sorted(res_sig)}")
out["gate"]["verdict"] = "PASS" if not out["gate"]["violations"] else "REJECT"
json.dump(out, sys.stdout, indent=1)
