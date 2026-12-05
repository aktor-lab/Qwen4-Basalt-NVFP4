#!/usr/bin/env python3
"""Aggregate internal run A1(RC2 6278d542)->B1(RC3 5ca68ce9 +screen)->A2 receipts (8K iterate, c=1,4,8,16,32,64).

Primary metric (pre-declared): median aggregate decode tok/s per c. E2E aggregate and per-stream also reported.
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path


def extract_sweep(receipt_path: Path) -> dict[int, dict]:
    d = json.loads(receipt_path.read_text(encoding="utf-8"))
    by_c: dict[int, list[dict]] = {}
    for cell in d.get("cells", []):
        c = int(cell["concurrency"])
        by_c.setdefault(c, []).append(cell)
    out: dict[int, dict] = {}
    for c, cells in sorted(by_c.items()):
        aggs = [float(x["median_agg_tok_s"]) for x in cells]
        streams = [float(x["median_stream_tok_s"]) for x in cells]
        dec_aggs = [float(x.get("median_agg_decode_tok_s") or x["median_stream_tok_s"] * c) for x in cells]
        ttfts = [float(x.get("median_ttft_s", 0.0)) for x in cells]
        out[c] = {
            "agg_tok_s": round(statistics.median(aggs), 3),
            "stream_tok_s": round(statistics.median(streams), 3),
            "decode_agg_tok_s": round(statistics.median(dec_aggs), 3),
            "ttft_s": round(statistics.median(ttfts), 4),
            "by_workload": {
                x["workload"]: {
                    "agg_tok_s": round(float(x["median_agg_tok_s"]), 3),
                    "stream_tok_s": round(float(x["median_stream_tok_s"]), 3),
                }
                for x in cells
            },
        }
    return out


def pct(b: float, a: float) -> float:
    return round((b - a) / a * 100.0, 2) if a > 0 else 0.0


def main() -> int:
    aba_dir = Path(sys.argv[1])
    out_summary = Path(sys.argv[2])
    out_gate_perf = Path(sys.argv[3])

    arms = {}
    for name in ("A1_parent", "B1_cand", "A2_parent"):
        adir = aba_dir / name
        arms[name] = {
            "8k": extract_sweep(adir / "receipt_8k.json"),
            "peak_rss_kib": int((adir / "peak_rss_kib").read_text().strip()) if (adir / "peak_rss_kib").is_file() else None,
            "min_memavail_kib": int((adir / "min_memavail_kib").read_text().strip()) if (adir / "min_memavail_kib").is_file() else None,
        }

    summary = {"arms": arms, "comparison": {"8k": {}}}
    cs = sorted(set(arms["A1_parent"]["8k"]) & set(arms["B1_cand"]["8k"]) & set(arms["A2_parent"]["8k"]))
    for c in cs:
        a1, b1, a2 = (arms[n]["8k"][c] for n in ("A1_parent", "B1_cand", "A2_parent"))
        row = {}
        for key, lab in (("decode_agg_tok_s", "dec"), ("agg_tok_s", "agg"), ("stream_tok_s", "stream")):
            am = round((a1[key] + a2[key]) / 2.0, 3)
            row[f"a1_{lab}"] = a1[key]
            row[f"b1_{lab}"] = b1[key]
            row[f"a2_{lab}"] = a2[key]
            row[f"a_mean_{lab}"] = am
            row[f"delta_{lab}_pct"] = pct(b1[key], am)
            row[f"a_spread_{lab}_pct"] = round(abs(a1[key] - a2[key]) / am * 100.0, 2) if am else 0.0
            row[f"sep_above_{lab}"] = b1[key] > max(a1[key], a2[key])
            row[f"sep_below_{lab}"] = b1[key] < min(a1[key], a2[key])
        summary["comparison"]["8k"][str(c)] = row

    out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    cmp8 = summary["comparison"]["8k"]
    gate_perf = {
        "8k_c1_tok_s": cmp8["1"]["b1_dec"],
        "8k_c8_tok_s": cmp8["8"]["b1_dec"],
        "base_8k_c1_tok_s": cmp8["1"]["a_mean_dec"],
        "base_8k_c8_tok_s": cmp8["8"]["a_mean_dec"],
        "metric": "median_agg_decode_tok_s",
    }
    out_gate_perf.write_text(json.dumps(gate_perf, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(cmp8, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
