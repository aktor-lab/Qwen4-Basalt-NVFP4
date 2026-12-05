#!/usr/bin/env python3
"""Item #209 ABBA summary: per arm, median over workloads of each metric, mean of the two bracketed reps;
delta vs control A (A1/A2 bracket). Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai)."""
import json, statistics, sys
from pathlib import Path
W = Path(sys.argv[1])
ARMS = {"A": ["A1", "A2"], "B1": ["B1a", "B1b"], "B2": ["B2a", "B2b"], "B3": ["B3a", "B3b"]}
METRICS = ["median_stream_tok_s", "median_agg_tok_s", "median_agg_decode_tok_s", "median_ttft_s"]
out = {"schema": "item209-abba/1", "order": ["A1", "B1a", "B2a", "B3a", "B3b", "B2b", "B1b", "A2"], "ctx": {}}
for ctx in ("8k", "short"):
    res = {}
    for c in (4, 8):
        cell = {}
        for m in METRICS:
            per = {}
            for arm, reps in ARMS.items():
                vals, valid = [], True
                for r in reps:
                    cells = [x for x in json.load(open(W / "abba" / r / f"receipt_{ctx}.json"))["cells"] if x["concurrency"] == c]
                    valid &= all(x["valid"] for x in cells)
                    vals.append(statistics.median(x[m] for x in cells))
                per[arm] = {"reps": dict(zip(reps, vals)), "mean": round(sum(vals) / 2, 3), "valid": valid,
                            "lo": min(vals), "hi": max(vals)}
            base = per["A"]["mean"]
            for arm in ("B1", "B2", "B3"):
                p = per[arm]
                p["delta_pct"] = round((p["mean"] / base - 1) * 100, 2) if base else None
                sep_win = p["lo"] > per["A"]["hi"]; sep_loss = p["hi"] < per["A"]["lo"]
                p["direction"] = ("win" if sep_win else "loss" if sep_loss else "overlap") if m != "median_ttft_s" else ("lower" if sep_loss else "higher" if sep_win else "overlap")
            cell[m] = per
        res[f"c{c}"] = cell
    out["ctx"][ctx] = res
(W / "abba_summary.json").write_text(json.dumps(out, indent=1) + "\n")
for ctx in ("8k", "short"):
    for c in ("c4", "c8"):
        for m in ("median_stream_tok_s", "median_agg_tok_s"):
            p = out["ctx"][ctx][c][m]
            print(ctx, c, m.replace("median_", ""), " | ".join(f"{a}={p[a]['mean']}" + (f"({p[a]['delta_pct']:+}% {p[a]['direction']})" if a != "A" else "") + ("" if p[a]["valid"] else "[INVALID]") for a in p))
