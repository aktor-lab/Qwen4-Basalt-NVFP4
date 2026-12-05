#!/usr/bin/env python3
"""Item #247/201 CR-1 per-lever ABBA aggregation (single binary 59d80849; A = levers off)."""
import json, statistics, sys
from pathlib import Path
W = Path(sys.argv[1])
ARMS = ["A", "B1", "B2", "B12"]
out = {"schema": "item201-cr1-abba/1", "modes": {}}
perf_gate = {}
for mode in ("spec8", "spec0"):
    runs = {}
    for d in sorted((W / "abba" / mode).iterdir()):
        rec = json.loads((d / "receipt.json").read_text())
        arm = d.name.split("_", 1)[1]
        by_c = {}
        for c in rec["cells"]:
            by_c.setdefault(c["concurrency"], []).append(c)
        m = {"valid_all": all(c.get("valid") for c in rec["cells"]), "peak_vram_mib": rec.get("peak_vram_mib")}
        for conc, cells in by_c.items():
            m[f"stream_c{conc}"] = statistics.mean(c["median_stream_tok_s"] for c in cells)
            m[f"agg_decode_c{conc}"] = statistics.mean(c["median_agg_decode_tok_s"] for c in cells)
            m[f"agg_e2e_c{conc}"] = statistics.mean(c["median_agg_tok_s"] for c in cells)
        runs.setdefault(arm, []).append({"run": d.name, **m})
    keys = ["stream_c1", "agg_decode_c4", "agg_decode_c8", "stream_c4", "stream_c8", "agg_e2e_c1", "agg_e2e_c4", "agg_e2e_c8"]
    arms = {}
    for arm in ARMS:
        rs = runs[arm]
        arms[arm] = {k: round(statistics.mean(r[k] for r in rs), 3) for k in keys}
        arms[arm]["runs"] = {k: [round(r[k], 3) for r in rs] for k in keys}
        arms[arm]["valid_all"] = all(r["valid_all"] for r in rs)
        arms[arm]["peak_vram_mib"] = max((r["peak_vram_mib"] or 0) for r in rs)
    a = arms["A"]
    a_drift = {k: round((max(a["runs"][k]) - min(a["runs"][k])) / statistics.mean(a["runs"][k]) * 100, 3) for k in keys}
    deltas = {}
    for arm in ARMS[1:]:
        deltas[arm] = {}
        for k in keys:
            b = arms[arm]
            deltas[arm][k] = {"delta_pct": round((b[k] - a[k]) / a[k] * 100, 3),
                              "separated": min(b["runs"][k]) > max(a["runs"][k]) or max(b["runs"][k]) < min(a["runs"][k])}
    out["modes"][mode] = {"arms": arms, "A_drift_pct": a_drift, "deltas_vs_A": deltas}
    print(f"== {mode} (A drift c1 {a_drift['stream_c1']}%, c4 {a_drift['agg_decode_c4']}%, c8 {a_drift['agg_decode_c8']}%)")
    print(f"  A   c1={a['stream_c1']:.2f} c4agg={a['agg_decode_c4']:.2f} c8agg={a['agg_decode_c8']:.2f}")
    for arm in ARMS[1:]:
        b = arms[arm]; dd = deltas[arm]
        print(f"  {arm:4s} c1={b['stream_c1']:.2f} ({dd['stream_c1']['delta_pct']:+.2f}%) c4agg={b['agg_decode_c4']:.2f} "
              f"({dd['agg_decode_c4']['delta_pct']:+.2f}%) c8agg={b['agg_decode_c8']:.2f} ({dd['agg_decode_c8']['delta_pct']:+.2f}%)")
    for arm in ARMS[1:]:
        perf_gate.setdefault(arm, {})[mode] = {"8k_c1_tok_s": arms[arm]["stream_c1"], "8k_c8_tok_s": arms[arm]["agg_e2e_c8"],
                                               "base_8k_c1_tok_s": a["stream_c1"], "base_8k_c8_tok_s": a["agg_e2e_c8"]}
out["all_valid"] = all(v["valid_all"] for m in out["modes"].values() for v in m["arms"].values())
(W / "abba_summary.json").write_text(json.dumps(out, indent=2) + "\n")
for arm, m in perf_gate.items():
    for mode, v in m.items():
        (W / f"perf_for_gate_{arm}_{mode}.json").write_text(json.dumps(v, indent=2) + "\n")
print("all_valid", out["all_valid"])
