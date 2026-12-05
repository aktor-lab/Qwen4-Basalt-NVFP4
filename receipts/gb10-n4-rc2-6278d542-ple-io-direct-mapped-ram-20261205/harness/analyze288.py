#!/usr/bin/env python3
"""Item #288 per-workload palindromic ABBA analyzer: --ple-io direct (A) vs mapped (B) vs ram (C).

prose, code, conv, structured reported separately; primary = unweighted prose+code+conv (never structured).
Concurrency judged on per-stream decode, ms/win and E2E agg (never bimodal median_agg_decode_tok_s).
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

I = Path.home() / "item288"
WORKLOADS = ("prose", "code", "conv", "structured")
PRIMARY = ("prose", "code", "conv")
CONCS = (1, 4, 8)
LEGS = {"A": ("a1", "a2"), "B": ("b1", "b2"), "C": ("c1", "c2")}
ARM_NAME = {"A": "direct", "B": "mapped", "C": "ram"}
PAIRS = (("A", "B"), ("A", "C"), ("B", "C"))


def pct(a, b):
    return round((b - a) / a * 100.0, 2) if a else None


def load(mode):
    out = {}
    for legs in LEGS.values():
        for leg in legs:
            d = I / "abba" / f"{mode}_{leg}"
            if not (d / "receipt.json").exists():
                return None
            rec = json.loads((d / "receipt.json").read_text())
            ls = json.loads((d / "leg_summary.json").read_text())
            cm = {(c["workload"], int(c["concurrency"])): c for c in rec.get("cells", [])}
            out[leg] = {"rec": rec, "ls": ls, "cm": cm, "te": ls.get("telemetry", {}).get("by_cell", {})}
    return out


def metric(arms, leg, wl, c, key):
    if key == "ms_per_win":
        return arms[leg]["te"].get(f"{wl}_c{c}", {}).get("median_ms_per_win")
    return arms[leg]["cm"][(wl, c)][key]


def compare(vals, x, y, lower_better=False):
    vx, vy = vals[x], vals[y]
    if any(v is None for v in vx + vy):
        return None
    mx, my = statistics.mean(vx), statistics.mean(vy)
    if lower_better:
        sep = max(vy) < min(vx)
        sep_worse = min(vy) > max(vx)
    else:
        sep = min(vy) > max(vx)
        sep_worse = max(vy) < min(vx)
    return {"x_mean": round(mx, 3), "y_mean": round(my, 3), "delta_pct": pct(mx, my),
            "sep_better": sep, "sep_worse": sep_worse}


def analyze_mode(mode):
    arms = load(mode)
    if arms is None:
        return None
    per_wl, primary = {}, {}
    for c in CONCS:
        per_wl[f"c{c}"] = {}
        for wl in WORKLOADS:
            cell = {}
            for key, lb in (("median_stream_tok_s", False), ("median_agg_tok_s", False), ("ms_per_win", True)):
                vals = {a: [metric(arms, l, wl, c, key) for l in legs] for a, legs in LEGS.items()}
                cell[key] = {
                    "legs_a1_b1_c1_c2_b2_a2": [None if v is None else round(v, 3) for v in
                                                [metric(arms, l, wl, c, key) for l in ("a1", "b1", "c1", "c2", "b2", "a2")]],
                    "means": {ARM_NAME[a]: (round(statistics.mean(v), 3) if None not in v else None) for a, v in vals.items()},
                    "spread_pct": {ARM_NAME[a]: (round(abs(v[0] - v[1]) / statistics.mean(v) * 100, 2) if None not in v else None)
                                   for a, v in vals.items()},
                }
                for x, y in PAIRS:
                    cell[key][f"{ARM_NAME[y]}_vs_{ARM_NAME[x]}"] = compare(vals, x, y, lb)
            cell["dl"] = {l: arms[l]["te"].get(f"{wl}_c{c}", {}).get("mean_dl") for l in ("a1", "b1", "c1", "c2", "b2", "a2")}
            cell["acc"] = {l: arms[l]["te"].get(f"{wl}_c{c}", {}).get("mean_acc_pct") for l in ("a1", "b1", "c1", "c2", "b2", "a2")}
            per_wl[f"c{c}"][wl] = cell
        prim = {}
        for key, lb in (("median_stream_tok_s", False), ("median_agg_tok_s", False), ("ms_per_win", True)):
            legv = {}
            for l in ("a1", "b1", "c1", "c2", "b2", "a2"):
                vs = [metric(arms, l, wl, c, key) for wl in PRIMARY]
                legv[l] = statistics.mean(vs) if None not in vs else None
            vals = {a: [legv[l] for l in legs] for a, legs in LEGS.items()}
            prim[key] = {"legs_a1_b1_c1_c2_b2_a2": [None if legv[l] is None else round(legv[l], 3) for l in ("a1", "b1", "c1", "c2", "b2", "a2")]}
            for x, y in PAIRS:
                prim[key][f"{ARM_NAME[y]}_vs_{ARM_NAME[x]}"] = compare(vals, x, y, lb)
        primary[f"c{c}"] = prim
    hygiene = {}
    for l in ("a1", "b1", "c1", "c2", "b2", "a2"):
        ls, rec = arms[l]["ls"], arms[l]["rec"]
        cells = rec.get("cells", [])
        hygiene[f"{mode}_{l}"] = {
            "ple_io": ls["ple_io"], "binary_sha256": ls["binary_sha256"],
            "valid_cells": f"{sum(1 for c in cells if c.get('valid', True))}/{len(cells)}",
            "ready_s": ls["ready_s"], "peak_rss_mib": ls["peak_rss_mib"], "min_memavail_mib": ls["min_memavail_mib"],
            "pswpout_delta": ls["vmstat_delta"].get("pswpout", 0),
            "parsed_rows": f"{ls['telemetry'].get('parsed_timed_rows')}/{ls['telemetry'].get('expected_timed_rows')}",
        }
    return {"per_workload": per_wl, "primary_prose_code_conv": primary, "hygiene": hygiene}


def main():
    out = {}
    for mode in ("df2", "plain"):
        r = analyze_mode(mode)
        if r is not None:
            out[mode] = r
    kills = []
    for g in sorted((I / "guard").glob("*.guard.log")):
        t = g.read_text(errors="replace")
        if "killed" in t:
            kills.append(g.name)
    out["memguard_logs_mentioning_kill"] = kills
    (I / "abba_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
