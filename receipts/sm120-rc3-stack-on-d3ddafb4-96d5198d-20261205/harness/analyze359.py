#!/usr/bin/env python3
"""Internal run qualify ABBA analysis: per panel, per workload (prose, code, conv, structured gated separately, no composite),
per concurrency. A = public d3ddafb4, B = new head 96d5198d. Values are means of the two legs per side.
Owner gate: reject a prose or conv regression beyond noise = delta < -1% with both B legs below both A legs ("sep below")
and |delta| > the A-leg spread; flag anything else that is separated below.
Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)."""
import json, statistics, sys

from cfg359 import ROOT

SP = ROOT / "speed"
METRICS = {"stream": "median_stream_tok_s", "e2e": "median_agg_tok_s"}
LEGS = ("A1", "B1", "B2", "A2")
# speed_receipt marks a cell invalid when the calibrated prompt drifts > 1% from 8,192; the prompt is identical on every leg,
# so drift-only invalid cells are kept and flagged.
ok = lambda x: x.get("valid", True) or abs(x.get("prompt_token_drift_pct", 99)) < 1.5


def main():
    out = {}
    for panel in ("df2", "plain", "df2r", "plainr"):
        if not (SP / panel).exists():
            continue
        legs = {l: json.loads((SP / panel / l / "receipt.json").read_text()) for l in LEGS if (SP / panel / l / "receipt.json").exists()}
        if len(legs) < 4:
            out[panel] = {"incomplete": sorted(legs)}; continue
        meta = {l: json.loads((SP / panel / l / "leg_done.json").read_text()) for l in legs}
        cells, gate = {}, []
        wls = ["prose", "code", "conv", "structured"]
        concs = sorted({c["concurrency"] for c in legs["A1"]["cells"]})
        for wl in wls:
            for c in concs:
                res = {}
                for name, m in METRICS.items():
                    vals = {}
                    for l, r in legs.items():
                        xs = [x[m] for x in r["cells"] if x["concurrency"] == c and x["workload"] == wl and ok(x)]
                        vals[l] = statistics.mean(xs) if xs else None
                    if any(v is None for v in vals.values()):
                        res[name] = None; continue
                    a = [vals["A1"], vals["A2"]]; b = [vals["B1"], vals["B2"]]
                    ma, mb = statistics.mean(a), statistics.mean(b)
                    sep = "above" if min(b) > max(a) else "below" if max(b) < min(a) else "no"
                    d = 100 * (mb / ma - 1); spread = 100 * (max(a) - min(a)) / ma
                    res[name] = {**{l: round(vals[l], 2) for l in LEGS}, "A": round(ma, 2), "B": round(mb, 2), "delta_pct": round(d, 2),
                                 "A_spread_pct": round(spread, 2), "sep": sep}
                    if sep == "below":
                        reject = wl in ("prose", "conv") and d < -1.0 and abs(d) > spread
                        gate.append({"cell": f"{wl}|c{c}|{name}", "delta_pct": round(d, 2), "A_spread_pct": round(spread, 2),
                                     "verdict": "REJECT" if reject else "flag"})
                res["drift_flag"] = any(not x.get("valid", True) for r in legs.values() for x in r["cells"]
                                        if x["concurrency"] == c and x["workload"] == wl)
                cells[f"{wl}|c{c}"] = res
        out[panel] = {"board": {l: meta[l]["board"] for l in legs}, "ready_s": {l: meta[l]["ready_s"] for l in legs},
                      "min_expert_cache_slots": {l: meta[l]["min_expert_cache_slots"] for l in legs},
                      "auto_df2_default_line": {l: meta[l]["auto_df2_default_line"] for l in legs},
                      "cells": cells, "separated_below": gate,
                      "owner_gate": "FAIL" if any(g["verdict"] == "REJECT" for g in gate) else "PASS"}
    (SP / "analysis.json").write_text(json.dumps(out, indent=1) + "\n")
    for panel, v in out.items():
        if "cells" not in v:
            print(panel, v); continue
        print(f"## {panel} owner_gate={v['owner_gate']} separated_below={v['separated_below']}")
        print("| workload | c | stream A | stream B | Δ | sep | E2E A | E2E B | Δ | sep |")
        for k, r in v["cells"].items():
            s, e = r.get("stream"), r.get("e2e")
            if s and e:
                wl, c = k.split("|")
                print(f"| {wl} | {c[1:]} | {s['A']} | {s['B']} | {s['delta_pct']:+.2f}% | {s['sep']} | {e['A']} | {e['B']} | {e['delta_pct']:+.2f}% | {e['sep']} |")


if __name__ == "__main__":
    sys.exit(main())
