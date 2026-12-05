#!/usr/bin/env python3
"""Aggregate internal run A1->B1->A2 receipts (short DecodeBench-matched + 8K iterate, c=1,2,4,8)."""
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
            "short": extract_sweep(adir / "receipt_short.json"),
            "8k": extract_sweep(adir / "receipt_8k.json"),
            "peak_rss_kib": int((adir / "peak_rss_kib").read_text().strip()) if (adir / "peak_rss_kib").is_file() else None,
            "min_memavail_kib": int((adir / "min_memavail_kib").read_text().strip()) if (adir / "min_memavail_kib").is_file() else None,
        }

    summary = {"arms": arms, "comparison": {"short": {}, "8k": {}}}
    for sw in ("short", "8k"):
        for c in (1, 2, 4, 8):
            a1 = arms["A1_parent"][sw][c]
            b1 = arms["B1_cand"][sw][c]
            a2 = arms["A2_parent"][sw][c]
            a_mean_agg = round((a1["agg_tok_s"] + a2["agg_tok_s"]) / 2.0, 3)
            a_mean_str = round((a1["stream_tok_s"] + a2["stream_tok_s"]) / 2.0, 3)
            a_min_agg = min(a1["agg_tok_s"], a2["agg_tok_s"])
            a_max_agg = max(a1["agg_tok_s"], a2["agg_tok_s"])
            a_spread_pct = round(abs(a1["agg_tok_s"] - a2["agg_tok_s"]) / a_mean_agg * 100.0, 2)
            summary["comparison"][sw][str(c)] = {
                "a1_agg": a1["agg_tok_s"],
                "b1_agg": b1["agg_tok_s"],
                "a2_agg": a2["agg_tok_s"],
                "a_mean_agg": a_mean_agg,
                "delta_agg_pct": pct(b1["agg_tok_s"], a_mean_agg),
                "a_spread_pct": a_spread_pct,
                "separated_above_max_a": b1["agg_tok_s"] > a_max_agg,
                "separated_below_min_a": b1["agg_tok_s"] < a_min_agg,
                "a1_stream": a1["stream_tok_s"],
                "b1_stream": b1["stream_tok_s"],
                "a2_stream": a2["stream_tok_s"],
                "a_mean_stream": a_mean_str,
                "delta_stream_pct": pct(b1["stream_tok_s"], a_mean_str),
            }

    out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # fast_gate.py Tier-2 perf JSON
    gate_perf = {
        "8k_c1_tok_s": arms["B1_cand"]["8k"][1]["agg_tok_s"],
        "8k_c8_tok_s": arms["B1_cand"]["8k"][8]["agg_tok_s"],
        "base_8k_c1_tok_s": summary["comparison"]["8k"]["1"]["a_mean_agg"],
        "base_8k_c8_tok_s": summary["comparison"]["8k"]["8"]["a_mean_agg"],
        "short_c4_base_tok_s": summary["comparison"]["short"]["4"]["a_mean_agg"],
        "short_c4_cand_tok_s": arms["B1_cand"]["short"][4]["agg_tok_s"],
        "short_c4_delta_pct": summary["comparison"]["short"]["4"]["delta_agg_pct"],
    }
    out_gate_perf.write_text(json.dumps(gate_perf, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["comparison"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
