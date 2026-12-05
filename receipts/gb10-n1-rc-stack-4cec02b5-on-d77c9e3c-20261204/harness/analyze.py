"""Internal run ABBA analysis: per-stream decode (median over workloads of median_stream_tok_s) and E2E aggregate.
base = mean(A1, A2) = d77c9e3c4a, cand = mean(B1, B2) = stacked RC 817913cb.  analyze.py <run_dir> -> abba_summary.json + markdown table."""
import json, statistics as st, sys
from pathlib import Path
R = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
rows, issues = [], []
def cells(arm):
    out = {}
    for f in ("receipt_qualify.json", "receipt_hic.json"):
        p = R / arm / f
        if not p.exists(): continue
        for c in json.loads(p.read_text())["cells"]:
            out.setdefault(c["concurrency"], []).append(c)
    return out
print("| Mode | c | per-stream decode A1 / B1 / B2 / A2 | base → cand | Δ | brackets separate | E2E agg base → cand | Δ |")
print("|---|---:|---|---|---:|---|---|---:|")
for mode in ("DF", "PL"):
    arms = {k: cells(f"{mode}_{k}") for k in ("A1", "B1", "B2", "A2")}
    for c in (1, 4, 8, 16, 32):
        if not all(c in arms[k] for k in arms): continue
        v = {}
        for k in arms:
            for x in arms[k][c]:
                if not x.get("valid") or not x.get("prompt_tokens_ok"): issues.append((f"{mode}_{k}", c, x["workload"]))
            v[k] = {m: st.median(x[m] for x in arms[k][c]) for m in ("median_stream_tok_s", "median_agg_tok_s", "median_agg_decode_tok_s", "median_ttft_s")}
        m, e = "median_stream_tok_s", "median_agg_tok_s"
        a = (v["A1"][m] + v["A2"][m]) / 2; b = (v["B1"][m] + v["B2"][m]) / 2
        sep = min(v["B1"][m], v["B2"][m]) > max(v["A1"][m], v["A2"][m]) or max(v["B1"][m], v["B2"][m]) < min(v["A1"][m], v["A2"][m])
        ea = (v["A1"][e] + v["A2"][e]) / 2; eb = (v["B1"][e] + v["B2"][e]) / 2
        r = {"mode": "dflash2" if mode == "DF" else "plain", "c": c, "arms": v,
             "stream": {"base_mean": round(a, 3), "cand_mean": round(b, 3), "delta_pct": round(100 * (b / a - 1), 2), "brackets_separate": sep},
             "e2e": {"base_mean": round(ea, 3), "cand_mean": round(eb, 3), "delta_pct": round(100 * (eb / ea - 1), 2)}}
        rows.append(r)
        print(f"| {r['mode']} | {c} | {v['A1'][m]:.2f} / {v['B1'][m]:.2f} / {v['B2'][m]:.2f} / {v['A2'][m]:.2f} | {a:.2f} → {b:.2f} | {100*(b/a-1):+.2f}% | {'yes' if sep else 'no'} | {ea:.2f} → {eb:.2f} | {100*(eb/ea-1):+.2f}% |")
summary = {"rows": rows, "invalid_cells": issues}
(R / "abba_summary.json").write_text(json.dumps(summary, indent=2))
print("invalid:", issues)
