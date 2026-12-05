"""Internal run analysis: cold A->B->B->A for B = df2_c4_cap=16 vs A = default DF2 (df2_busy_slots=8) on CAS 8925618a.
Metric: E2E aggregate tok/s (median over workloads of median_agg_tok_s) and per-stream decode. analyze.py <raw_dir> -> abba_summary.json"""
import json, statistics as st, sys
from pathlib import Path
R = Path(sys.argv[1] if len(sys.argv) > 1 else "raw")
def cells(arm, sw):
    out = {}
    for c in json.loads((R / arm / f"receipt_{sw}.json").read_text())["cells"]:
        out.setdefault(c["concurrency"], []).append(c)
    return out
rows = []
print("| Sweep | c | E2E agg A1 / B1 / B2 / A2 | A → B | Δ | separated | per-stream A → B | Δ |")
print("|---|---:|---|---|---:|---|---|---:|")
for sw in ("db248", "i8k"):
    arms = {k: cells(f"ABBA_{k}", sw) for k in ("A1", "B1", "B2", "A2")}
    for c in (2, 4, 8):
        v = {k: {m: st.median(x[m] for x in arms[k][c]) for m in ("median_agg_tok_s", "median_stream_tok_s")} for k in arms}
        e, s = "median_agg_tok_s", "median_stream_tok_s"
        a = (v["A1"][e] + v["A2"][e]) / 2; b = (v["B1"][e] + v["B2"][e]) / 2
        sa = (v["A1"][s] + v["A2"][s]) / 2; sb = (v["B1"][s] + v["B2"][s]) / 2
        sep = min(v["B1"][e], v["B2"][e]) > max(v["A1"][e], v["A2"][e]) or max(v["B1"][e], v["B2"][e]) < min(v["A1"][e], v["A2"][e])
        rows.append({"sweep": sw, "c": c, "arms": v, "agg": {"A": round(a, 2), "B": round(b, 2), "delta_pct": round(100 * (b / a - 1), 2), "separated": sep},
                     "stream": {"A": round(sa, 2), "B": round(sb, 2), "delta_pct": round(100 * (sb / sa - 1), 2)}})
        print(f"| {sw} | {c} | {v['A1'][e]:.2f} / {v['B1'][e]:.2f} / {v['B2'][e]:.2f} / {v['A2'][e]:.2f} | {a:.2f} → {b:.2f} | {100*(b/a-1):+.2f}% | {'yes' if sep else 'no'} | {sa:.2f} → {sb:.2f} | {100*(sb/sa-1):+.2f}% |")
(R.parent / "abba_summary.json").write_text(json.dumps({"A": "df2_busy_slots=8", "B": "df2_busy_slots=8,df2_c4_cap=16", "rows": rows}, indent=2) + "\n")
