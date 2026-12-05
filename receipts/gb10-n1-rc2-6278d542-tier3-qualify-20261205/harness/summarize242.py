#!/usr/bin/env python3
"""Internal run ABBA summarizer: per-stream decode, E2E agg, ms/win (A=mean(A1,A2), B=mean(B1,B2)); never bimodal median_agg_decode_tok_s."""
import json, statistics as st, sys
from pathlib import Path
root = Path(sys.argv[1]); abba = root / "abba"
out = {"protocol": "cold A1->B1->B2->A2, --profile qualify (8192 calibrated, code/prose/structured, 400 tok, 3 reps)", "modes": {}}
mean = lambda xs: round(st.mean(xs), 4) if xs else None
for mode, concs in (("df2", (1, 4, 8)), ("plain", (1, 4, 8, 16, 32))):
    arms = {}
    for leg in ("a1", "b1", "b2", "a2"):
        n = f"{mode}_{leg}"; rec = json.loads((abba / n / "receipt.json").read_text()); ls = json.loads((abba / n / "leg_summary.json").read_text())
        mk = (abba / n / f"{n}.min_kib"); 
        arms[leg] = {"rec": rec, "ls": ls, "min_kib": int(mk.read_text()) if mk.exists() else None}
    cells = {}
    for c in concs:
        row = {"per_arm": {}}
        for leg, a in arms.items():
            cs = [x for x in a["rec"]["cells"] if x["concurrency"] == c and x["ctx"] == 8192]
            bc = a["ls"]["telemetry"]["by_cell"]
            row["per_arm"][leg] = {
                "stream": mean([x["median_stream_tok_s"] for x in cs]),
                "agg": mean([x["median_agg_tok_s"] for x in cs]),
                "ms_win": mean([bc[f"{x['workload']}_c{c}"]["mean_ms_per_win"] for x in cs if f"{x['workload']}_c{c}" in bc]),
                "dl": mean([bc[f"{x['workload']}_c{c}"]["mean_dl"] for x in cs if bc.get(f"{x['workload']}_c{c}", {}).get("mean_dl") is not None]),
                "valid": sum(1 for x in cs if x["valid"]), "n": len(cs),
                "by_workload": {x["workload"]: {"stream": x["median_stream_tok_s"], "agg": x["median_agg_tok_s"]} for x in cs},
            }
        pa = row["per_arm"]
        for k in ("stream", "agg", "ms_win"):
            A = [pa["a1"][k], pa["a2"][k]]; B = [pa["b1"][k], pa["b2"][k]]
            if None in A + B:
                continue
            a, b = st.mean(A), st.mean(B)
            better = (b < a) if k == "ms_win" else (b > a)
            delta = ((a / b - 1) if k == "ms_win" else (b / a - 1)) * 100  # win-rate delta for ms_win
            sep = (min(B) > max(A)) if k != "ms_win" else (max(B) < min(A))
            sep_worse = (max(B) < min(A)) if k != "ms_win" else (min(B) > max(A))
            row[k] = {"base": round(a, 3), "cand": round(b, 3), "delta_pct": round(delta, 2), "sep_better": sep, "sep_worse": sep_worse}
        cells[f"c{c}"] = row
    hyg = {leg: {"commit": a["ls"]["commit"], "sha": a["ls"]["binary_sha256"][:8], "rc": a["ls"]["rc"], "peak_rss_mib": a["ls"]["peak_rss_mib"],
                 "min_memavail_mib": a["ls"]["min_memavail_mib"], "pswpout": a["ls"]["vmstat_delta"].get("pswpout"),
                 "pdl": a["ls"]["telemetry"]["pdl_counts"], "rows": f"{a['ls']['telemetry']['timed_rows_parsed']}/{a['ls']['telemetry']['timed_rows_expected']}",
                 "valid_cells": sum(1 for x in a["rec"]["cells"] if x["valid"]), "total_cells": len(a["rec"]["cells"]),
                 "peak_vram_mib": a["rec"].get("peak_vram_mib"), "clocks": a["rec"].get("clocks")} for leg, a in arms.items()}
    out["modes"][mode] = {"cells": cells, "arms": hyg}
(root / "abba_summary.json").write_text(json.dumps(out, indent=2) + "\n")
for mode, m in out["modes"].items():
    for c, r in m["cells"].items():
        pa = r["per_arm"]; s = r["stream"]; g = r["agg"]; w = r.get("ms_win")
        print(f"{mode:5} {c:4} stream A1/B1/B2/A2 {pa['a1']['stream']:.2f}/{pa['b1']['stream']:.2f}/{pa['b2']['stream']:.2f}/{pa['a2']['stream']:.2f} "
              f"{s['base']:.2f}->{s['cand']:.2f} {s['delta_pct']:+.2f}% sep={s['sep_better']} worse={s['sep_worse']} | agg {g['base']:.2f}->{g['cand']:.2f} {g['delta_pct']:+.2f}% sep={g['sep_better']} "
              f"| ms/win {w['base'] if w else '-'}->{w['cand'] if w else '-'} {w['delta_pct'] if w else '-'}% | dl {[pa[l]['dl'] for l in ('a1','b1','b2','a2')]}")
    for leg, h in m["arms"].items():
        print("  ", mode, leg, h)
