import json, glob, statistics as st, sys
from pathlib import Path
R = Path(sys.argv[1] if len(sys.argv) > 1 else "abba")
arms = {}
for p in sorted(R.glob("*/receipt.json")):
    d = json.loads(p.read_text()); arms[p.parent.name] = d
def cells(d):
    out = {}
    for c in d["cells"]:
        out.setdefault(c["concurrency"], []).append(c)
    return out
rows = []
issues = []
for mode in ("DF", "PL"):
    names = {k: next(n for n in arms if n.startswith(f"{mode}_{k}")) for k in ("A1", "B1", "B2", "A2")}
    for c in (1, 4, 8, 16, 32):
        vals = {}
        for k, n in names.items():
            cs = cells(arms[n])[c]
            for x in cs:
                if not x.get("valid") or not x.get("prompt_tokens_ok"): issues.append((n, c, x["workload"]))
            vals[k] = {m: st.median([x[m] for x in cs]) for m in ("median_agg_decode_tok_s", "median_agg_tok_s", "median_stream_tok_s", "median_ttft_s")}
        r = {"mode": "dflash2" if mode == "DF" else "plain", "c": c, "arms": vals}
        for m, lab in (("median_agg_decode_tok_s", "decode"), ("median_agg_tok_s", "e2e")):
            a = (vals["A1"][m] + vals["A2"][m]) / 2; b = (vals["B1"][m] + vals["B2"][m]) / 2
            amax = max(vals["A1"][m], vals["A2"][m]); bmin = min(vals["B1"][m], vals["B2"][m])
            r[lab] = {"base_mean": round(a, 2), "cand_mean": round(b, 2), "delta_pct": round(100 * (b / a - 1), 2),
                      "faster_control_delta_pct": round(100 * (b / amax - 1), 2),
                      "brackets_separate": bmin > amax or max(vals["B1"][m], vals["B2"][m]) < min(vals["A1"][m], vals["A2"][m])}
        rows.append(r)
summary = {"rows": rows, "invalid_cells": issues,
           "peak_vram_mib": {n: arms[n].get("peak_vram_mib") for n in arms}}
Path("abba_summary.json").write_text(json.dumps(summary, indent=2))
print("| Mode | c | A1 | B1 | B2 | A2 | base→cand decode agg | Δ | faster-ctl Δ | sep | E2E Δ |")
for r in rows:
    v = r["arms"]; m = "median_agg_decode_tok_s"
    print(f"| {r['mode']} | {r['c']} | {v['A1'][m]:.2f} | {v['B1'][m]:.2f} | {v['B2'][m]:.2f} | {v['A2'][m]:.2f} | {r['decode']['base_mean']} → {r['decode']['cand_mean']} | {r['decode']['delta_pct']:+.2f}% | {r['decode']['faster_control_delta_pct']:+.2f}% | {r['decode']['brackets_separate']} | {r['e2e']['delta_pct']:+.2f}% |")
print("invalid:", issues)

print()
print("| Mode | c | per-stream decode A1 / B1 / B2 / A2 | base→cand (mean) | Δ | brackets separate | E2E agg base→cand | Δ |")
print("|---|---:|---|---|---:|---|---|---:|")
for r in rows:
    v = r["arms"]; m = "median_stream_tok_s"; e = "median_agg_tok_s"
    a = (v["A1"][m] + v["A2"][m]) / 2; b = (v["B1"][m] + v["B2"][m]) / 2
    sep = min(v["B1"][m], v["B2"][m]) > max(v["A1"][m], v["A2"][m]) or max(v["B1"][m], v["B2"][m]) < min(v["A1"][m], v["A2"][m])
    ea = (v["A1"][e] + v["A2"][e]) / 2; eb = (v["B1"][e] + v["B2"][e]) / 2
    r["stream"] = {"base_mean": round(a, 3), "cand_mean": round(b, 3), "delta_pct": round(100 * (b / a - 1), 2), "brackets_separate": sep}
    print(f"| {r['mode']} | {r['c']} | {v['A1'][m]:.2f} / {v['B1'][m]:.2f} / {v['B2'][m]:.2f} / {v['A2'][m]:.2f} | {a:.2f} → {b:.2f} | {100*(b/a-1):+.2f}% | {'yes' if sep else 'no'} | {ea:.2f} → {eb:.2f} | {100*(eb/ea-1):+.2f}% |")
summary["rows"] = rows
Path("abba_summary.json").write_text(json.dumps(summary, indent=2))
