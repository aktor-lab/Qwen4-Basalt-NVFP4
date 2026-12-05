#!/usr/bin/env python3
"""Item #258 ABBA aggregation: A = RC1 4e74c440, B = Optbot #163 bc37bcf3 (toolchain-matched); argv[2] = abba subdir.
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai)."""
import json, statistics, sys
from pathlib import Path
W = Path(sys.argv[1])
SUB = sys.argv[2]
out = {"schema": "item258-optbot163-abba/1", "sweeps": {}}
for sw in ("short", "i8k"):
    runs = {}
    for d in sorted((W / SUB).iterdir()):
        f = d / f"receipt_{sw}.json"
        if not f.exists():
            continue
        rec = json.loads(f.read_text())
        arm = d.name.split("_", 1)[1]
        by_c = {}
        for c in rec["cells"]:
            by_c.setdefault(c["concurrency"], []).append(c)
        m = {"valid_all": all(c.get("valid") for c in rec["cells"]), "peak_vram_mib": rec.get("peak_vram_mib")}
        for conc, cells in by_c.items():
            m[f"agg_e2e_c{conc}"] = statistics.median(c["median_agg_tok_s"] for c in cells)
            m[f"stream_c{conc}"] = statistics.median(c["median_stream_tok_s"] for c in cells)
        runs.setdefault(arm, []).append({"run": d.name, **m})
    if not runs:
        continue
    keys = [k for k in runs["A"][0] if k.startswith(("agg_e2e", "stream"))]
    arms = {}
    for arm in ("A", "B"):
        rs = runs[arm]
        arms[arm] = {k: round(statistics.mean(r[k] for r in rs), 3) for k in keys}
        arms[arm]["runs"] = {k: [round(r[k], 3) for r in rs] for k in keys}
        arms[arm]["valid_all"] = all(r["valid_all"] for r in rs)
        arms[arm]["peak_vram_mib"] = max((r["peak_vram_mib"] or 0) for r in rs)
    a, b = arms["A"], arms["B"]
    drift = {k: round((max(a["runs"][k]) - min(a["runs"][k])) / statistics.mean(a["runs"][k]) * 100, 3) for k in keys}
    deltas = {k: {"delta_pct": round((b[k] - a[k]) / a[k] * 100, 3),
                  "separated": min(b["runs"][k]) > max(a["runs"][k]) or max(b["runs"][k]) < min(a["runs"][k])} for k in keys}
    out["sweeps"][sw] = {"arms": arms, "A_drift_pct": drift, "B_vs_A": deltas}
    print(f"== {sw}")
    for k in sorted(keys, key=lambda x: (x.split('_c')[0], int(x.rsplit('c', 1)[1]))):
        print(f"  {k:14s} A={a[k]:8.2f} B={b[k]:8.2f} {deltas[k]['delta_pct']:+6.2f}% sep={deltas[k]['separated']} A-drift={drift[k]}%")
out["all_valid"] = all(v["valid_all"] for s in out["sweeps"].values() for v in s["arms"].values())
(W / f"{SUB}_summary.json").write_text(json.dumps(out, indent=2) + "\n")
s = out["sweeps"].get("i8k", out["sweeps"].get("short"))
(W / ("perf_for_gate.json" if SUB == "abba_s8" else f"perf_for_gate_{SUB}.json")).write_text(json.dumps({
    "8k_c1_tok_s": s["arms"]["B"]["stream_c1"], "8k_c8_tok_s": s["arms"]["B"]["agg_e2e_c8"],
    "base_8k_c1_tok_s": s["arms"]["A"]["stream_c1"], "base_8k_c8_tok_s": s["arms"]["A"]["agg_e2e_c8"]}, indent=2) + "\n")
print("all_valid", out["all_valid"])
