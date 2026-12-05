#!/usr/bin/env python3
"""Item #245 ABBA aggregation (A = parent 20031013 toolchain-matched, B = cand 87f04e88)."""
import json
import statistics
import sys
from pathlib import Path

W = Path(sys.argv[1])
ARMS = {"A": ["A1_parent_20031013", "A2_parent_20031013"], "B": ["B1_cand_87f04e88", "B2_cand_87f04e88"]}
arms = {}
for names in ARMS.values():
    for n in names:
        rec = json.loads((W / "abba" / n / "receipt.json").read_text())
        probe = json.loads((W / "abba" / n / "session_probe.json").read_text())
        by_c = {}
        for c in rec["cells"]:
            by_c.setdefault(c["concurrency"], []).append(c)
        m = {"valid_all": all(c.get("valid") for c in rec["cells"]), "peak_vram_mib": rec.get("peak_vram_mib"),
             "drafter_mib": rec.get("drafter_mib"), "session_pin_c8_agg": probe["mean_agg_tok_s"],
             "all_resident": probe.get("all_resident")}
        for conc, cells in by_c.items():
            m[f"stream_c{conc}"] = statistics.mean(c["median_stream_tok_s"] for c in cells)
            m[f"agg_e2e_c{conc}"] = statistics.mean(c["median_agg_tok_s"] for c in cells)
            m[f"agg_decode_c{conc}"] = statistics.mean(c["median_agg_decode_tok_s"] for c in cells)
        arms[n] = m

metrics = [k for k in arms[ARMS["A"][0]] if isinstance(arms[ARMS["A"][0]][k], (int, float)) and not isinstance(arms[ARMS["A"][0]][k], bool)]
cmp = {}
for k in metrics:
    a = [arms[n][k] for n in ARMS["A"]]
    b = [arms[n][k] for n in ARMS["B"]]
    if None in a or None in b:
        continue
    ma, mb = statistics.mean(a), statistics.mean(b)
    cmp[k] = {"A": round(ma, 3), "B": round(mb, 3), "delta_pct": round((mb - ma) / ma * 100, 3) if ma else None,
              "A_arms": a, "B_arms": b,
              "separated": min(b) > max(a) or max(b) < min(a),
              "B_vs_higher_A_pct": round((mb - max(a)) / max(a) * 100, 3) if max(a) else None}
summary = {"schema": "item245-abba/1", "arms": arms, "comparison_B_vs_A": cmp,
           "all_valid": all(v["valid_all"] for v in arms.values())}
(W / "abba_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
(W / "perf_for_gate.json").write_text(json.dumps({
    "8k_c1_tok_s": cmp["stream_c1"]["B"], "8k_c8_tok_s": cmp["agg_e2e_c8"]["B"],
    "base_8k_c1_tok_s": cmp["stream_c1"]["A"], "base_8k_c8_tok_s": cmp["agg_e2e_c8"]["A"]}, indent=2) + "\n")
for k, v in cmp.items():
    print(f"{k:22s} A={v['A']:>10} B={v['B']:>10} {v['delta_pct']:+.3f}% sep={v['separated']}")
print("all_valid", summary["all_valid"])
