#!/usr/bin/env python3
"""Internal run ABBA summary: unpinned (A1,A2) vs taskset X925 (B1,B2). usage: analyze216.py <abba_dir>"""
import json, pathlib, statistics as st, sys
root = pathlib.Path(sys.argv[1])
LEGS = ["a1", "b1", "b2", "a2"]

def cmp(vals):
    a = [vals["a1"], vals["a2"]]; b = [vals["b1"], vals["b2"]]
    if any(v is None for v in a + b):
        return None
    ma, mb = st.mean(a), st.mean(b)
    sep = min(b) > max(a) or max(b) < min(a)
    return {"A1": vals["a1"], "B1": vals["b1"], "B2": vals["b2"], "A2": vals["a2"],
            "mean_A": round(ma, 3), "mean_B": round(mb, 3),
            "delta_pct": round(100 * (mb - ma) / ma, 2) if ma else None,
            "a_spread_pct": round(100 * abs(a[0] - a[1]) / ma, 2) if ma else None,
            "b_spread_pct": round(100 * abs(b[0] - b[1]) / mb, 2) if mb else None,
            "separated": sep, "direction": ("up" if mb > ma else "down") if sep else "overlap"}

out = {"item": 216, "card_id": "sm121-spark-x925-taskset-pin-ab", "commit": "20031013",
       "binary_sha256": "49680e7aa98dc5d54abd0cd55dd566057b23d88b129c7abac931cd9796ba0ae8",
       "comparison": "taskset -c 5-9,15-19 (B1,B2) vs unpinned (A1,A2), identical binary",
       "modes": {}, "invalid_cells": [], "legs": {}}
for mode in ("df2", "plain"):
    recs, tel = {}, {}
    for l in LEGS:
        d = root / f"{mode}_{l}"
        ls = json.loads((d / "leg_summary.json").read_text())
        rc = json.loads((d / "receipt.json").read_text()) if (d / "receipt.json").exists() else {"cells": []}
        recs[l] = {f'{c["workload"]}_c{c["concurrency"]}': c for c in rc["cells"]}
        tel[l] = ls["telemetry"]["by_cell"]
        out["legs"][f"{mode}_{l}"] = {"rc": ls["rc"], "pin": ls.get("pin"), "ready_s": ls.get("ready_s"),
            "peak_rss_mib": ls.get("peak_rss_mib"), "min_memavail_mib": ls.get("min_memavail_mib"),
            "timed_rows": f'{ls["telemetry"]["timed_rows_parsed"]}/{ls["telemetry"]["timed_rows_expected"]}',
            "affinity": sorted({(p["comm"], p["cpus_allowed_list"]) for p in (ls.get("affinity") or [])})}
        for k, c in recs[l].items():
            if not c.get("valid"):
                out["invalid_cells"].append(f"{mode}_{l}:{k}")
    cells = sorted(recs["a1"])
    m = {"cells": {}, "pooled": {}}
    for k in cells:
        g = lambda f, src: {l: (src[l].get(k) or {}).get(f) for l in LEGS}
        m["cells"][k] = {
            "per_stream_tok_s": cmp(g("median_stream_tok_s", recs)),
            "e2e_agg_tok_s": cmp(g("median_agg_tok_s", recs)),
            "ttft_s": cmp(g("median_ttft_s", recs)),
            "step_rate_hz": cmp(g("mean_step_rate_hz", tel)),
            "mean_dl": cmp(g("mean_dl", tel)),
            "acc_pct": cmp(g("mean_acc_pct", tel)),
        }
    for c in (1, 4, 8):
        ks = [k for k in cells if k.endswith(f"_c{c}")]
        def pool(f, src):
            vals = {}
            for l in LEGS:
                xs = [(src[l].get(k) or {}).get(f) for k in ks]
                vals[l] = round(st.mean(xs), 3) if xs and all(x is not None for x in xs) else None
            return cmp(vals)
        m["pooled"][f"c{c}"] = {
            "per_stream_tok_s": pool("median_stream_tok_s", recs),
            "e2e_agg_tok_s": pool("median_agg_tok_s", recs),
            "ttft_s": pool("median_ttft_s", recs),
            "step_rate_hz": pool("mean_step_rate_hz", tel),
            "mean_dl": pool("mean_dl", tel),
            "acc_pct": pool("mean_acc_pct", tel),
        }
    out["modes"][mode] = m
out["all_cells_valid"] = not out["invalid_cells"]
print(json.dumps(out, indent=2))
