#!/usr/bin/env python3
"""Item #278 ABBA aggregate: per workload x concurrency, A = mean(A1, A2) (6278d542), B = mean(B1, B2) (cea5baa9).
Gate (default DF2 path): REJECT when B regresses prose or conv beyond max(1.0 %, the A1->A2 drift) at c=1 or c=4
(c=8 reported; flagged if beyond max(2 %, drift)), regardless of structured/code gains.
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai)."""
import json, sys
from pathlib import Path
W = Path(sys.argv[1]); SUB = sys.argv[2] if len(sys.argv) > 2 else "abba"; D = W / SUB; SFX = "" if SUB == "abba" else "_" + SUB.split("_", 1)[1]
arms = sorted(p for p in D.iterdir() if p.is_dir())
cells = {}
for p in arms:
    s = json.loads((p / "arm_stats.json").read_text())
    for tag, c in s.get("cells", {}).items():
        cells.setdefault(tag, {})[p.name] = c
rows, verdict, flags = [], "PASS", []
def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None
for tag in sorted(cells, key=lambda t: (t.split("_c")[0], int(t.split("_c")[1]))):
    wl, c = tag.split("_c")
    by = cells[tag]
    def v(arm, k):
        return [by[n].get(k) for n in sorted(by) if n.split("_", 1)[1] == arm]
    a_s, b_s = v("A", "median_stream_tok_s"), v("B", "median_stream_tok_s")
    a_g, b_g = v("A", "median_agg_decode_tok_s"), v("B", "median_agg_decode_tok_s")
    A, B = mean(a_s), mean(b_s)
    drift = abs(a_s[1] - a_s[0]) / a_s[0] * 100 if len(a_s) == 2 and None not in a_s and a_s[0] else None
    d = (B - A) / A * 100 if A and B else None
    r = {"workload": wl, "c": int(c), "A_stream": a_s, "B_stream": b_s, "A_mean": A, "B_mean": B, "delta_pct": d,
         "A_drift_pct": drift, "A_agg": a_g, "B_agg": b_g, "A_agg_mean": mean(a_g), "B_agg_mean": mean(b_g),
         "A_dl": mean(v("A", "dl")), "B_dl": mean(v("B", "dl")), "A_verify_ms": mean(v("A", "verify_step_ms")),
         "B_verify_ms": mean(v("B", "verify_step_ms"))}
    tol = max(1.0 if int(c) < 8 else 2.0, drift or 0.0)
    r["tolerance_pct"] = tol
    if d is not None and d < -tol:
        f = f"{wl} c={c} {d:+.2f}% (tol {tol:.2f}%)"
        flags.append(f)
        if wl in ("prose", "conv") and int(c) < 8:
            verdict = "REJECT"
    rows.append(r)
c1 = [r for r in rows if r["c"] == 1]; c8 = [r for r in rows if r["c"] == 8]
perf = {"8k_c1_tok_s": mean([r["B_mean"] for r in c1]), "8k_c8_tok_s": mean([r["B_agg_mean"] for r in c8]),
        "base_8k_c1_tok_s": mean([r["A_mean"] for r in c1]), "base_8k_c8_tok_s": mean([r["A_agg_mean"] for r in c8])}
out = {"schema": "item278-abba/1", "arm_order": [p.name for p in arms], "verdict": verdict, "flags": flags,
       "rows": rows, "perf_for_gate": perf}
(W / f"abba{SFX}_summary.json").write_text(json.dumps(out, indent=1) + "\n")
(W / f"perf_for_gate{SFX}.json").write_text(json.dumps(perf) + "\n")
fmt = lambda x: "-" if x is None else f"{x:.2f}"
lines = ["| workload | c | A stream (A1/A2) | B stream (B1/B2) | delta | A drift | A agg | B agg | dl A->B | verify ms A->B |",
         "|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    lines.append(f"| {r['workload']} | {r['c']} | {fmt(r['A_mean'])} ({'/'.join(fmt(x) for x in r['A_stream'])}) | "
                 f"{fmt(r['B_mean'])} ({'/'.join(fmt(x) for x in r['B_stream'])}) | {fmt(r['delta_pct'])}% | {fmt(r['A_drift_pct'])}% | "
                 f"{fmt(r['A_agg_mean'])} | {fmt(r['B_agg_mean'])} | {fmt(r['A_dl'])}->{fmt(r['B_dl'])} | {fmt(r['A_verify_ms'])}->{fmt(r['B_verify_ms'])} |")
(W / f"abba{SFX}_table.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines)); print("VERDICT", verdict, flags)
