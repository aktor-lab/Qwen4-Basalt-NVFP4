#!/usr/bin/env python3
"""Item #273 per-workload ABBA analyzer (prose, code, conv, structured reported separately)."""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

I = Path.home() / "item273"
WORKLOADS = ("prose", "code", "conv", "structured")
PRIMARY = ("prose", "code", "conv")
CONCS = (1, 4, 8)


def load_arm(mode: str, leg: str):
    d = I / "abba" / f"{mode}_{leg}"
    rec = json.loads((d / "receipt.json").read_text())
    ls = json.loads((d / "leg_summary.json").read_text())
    return rec, ls


def cell_map(rec: dict) -> dict[tuple[str, int], dict]:
    out = {}
    for c in rec.get("cells", []):
        out[(c["workload"], int(c["concurrency"]))] = c
    return out


def pct(a: float, b: float) -> float:
    return round((b - a) / a * 100.0, 2) if a else 0.0


def analyze_mode(mode: str) -> dict | None:
    arms = {}
    for leg in ("a1", "b1", "b2", "a2"):
        p = I / "abba" / f"{mode}_{leg}" / "receipt.json"
        if not p.exists():
            return None
        arms[leg] = load_arm(mode, leg)

    cm = {leg: cell_map(arms[leg][0]) for leg in ("a1", "b1", "b2", "a2")}
    te = {leg: arms[leg][1].get("telemetry", {}).get("by_cell", {}) for leg in ("a1", "b1", "b2", "a2")}

    per_wl = {}
    for c in CONCS:
        per_wl[f"c{c}"] = {}
        for wl in WORKLOADS:
            sa = [cm["a1"][(wl, c)]["median_stream_tok_s"], cm["a2"][(wl, c)]["median_stream_tok_s"]]
            sb = [cm["b1"][(wl, c)]["median_stream_tok_s"], cm["b2"][(wl, c)]["median_stream_tok_s"]]
            ea = [cm["a1"][(wl, c)]["median_agg_tok_s"], cm["a2"][(wl, c)]["median_agg_tok_s"]]
            eb = [cm["b1"][(wl, c)]["median_agg_tok_s"], cm["b2"][(wl, c)]["median_agg_tok_s"]]
            tk = f"{wl}_c{c}"
            ma = [te["a1"].get(tk, {}).get("median_ms_per_win"), te["a2"].get(tk, {}).get("median_ms_per_win")]
            mb = [te["b1"].get(tk, {}).get("median_ms_per_win"), te["b2"].get(tk, {}).get("median_ms_per_win")]
            dla = [te["a1"].get(tk, {}).get("mean_dl"), te["a2"].get(tk, {}).get("mean_dl")]
            dlb = [te["b1"].get(tk, {}).get("mean_dl"), te["b2"].get(tk, {}).get("mean_dl")]
            acca = [te["a1"].get(tk, {}).get("mean_acc_pct"), te["a2"].get(tk, {}).get("mean_acc_pct")]
            accb = [te["b1"].get(tk, {}).get("mean_acc_pct"), te["b2"].get(tk, {}).get("mean_acc_pct")]

            sa_m, sb_m = statistics.mean(sa), statistics.mean(sb)
            ea_m, eb_m = statistics.mean(ea), statistics.mean(eb)
            ma_ok = all(x is not None for x in ma + mb)
            ma_m = statistics.mean(ma) if ma_ok else None
            mb_m = statistics.mean(mb) if ma_ok else None

            per_wl[f"c{c}"][wl] = {
                "stream_a1_b1_b2_a2": [round(sa[0], 2), round(sb[0], 2), round(sb[1], 2), round(sa[1], 2)],
                "stream_a_mean": round(sa_m, 2),
                "stream_b_mean": round(sb_m, 2),
                "stream_delta_pct": pct(sa_m, sb_m),
                "stream_delta_vs_best_a_pct": pct(max(sa), sb_m),
                "stream_a_spread_pct": round(abs(sa[0] - sa[1]) / sa_m * 100.0, 2) if sa_m else 0.0,
                "stream_sep_up": min(sb) > max(sa),
                "stream_sep_down": max(sb) < min(sa),
                "e2e_a_mean": round(ea_m, 2),
                "e2e_b_mean": round(eb_m, 2),
                "e2e_delta_pct": pct(ea_m, eb_m),
                "e2e_sep_up": min(eb) > max(ea),
                "ms_win_a1_b1_b2_a2": [round(ma[0], 3), round(mb[0], 3), round(mb[1], 3), round(ma[1], 3)] if ma_ok else None,
                "ms_win_a_mean": round(ma_m, 3) if ma_ok else None,
                "ms_win_b_mean": round(mb_m, 3) if ma_ok else None,
                "ms_win_delta_pct": pct(ma_m, mb_m) if ma_ok else None,
                "win_rate_delta_pct": round((ma_m / mb_m - 1.0) * 100.0, 2) if ma_ok else None,
                "ms_win_sep_better": (max(mb) < min(ma)) if ma_ok else None,
                "dl_a1_b1_b2_a2": [dla[0], dlb[0], dlb[1], dla[1]],
                "acc_a1_b1_b2_a2": [acca[0], accb[0], accb[1], acca[1]],
            }

    # Unweighted primary prose+code+conv summary per concurrency (NEVER includes structured)
    primary_summary = {}
    for c in CONCS:
        p_a = {leg: statistics.mean([cm[leg][(wl, c)]["median_stream_tok_s"] for wl in PRIMARY]) for leg in ("a1", "b1", "b2", "a2")}
        ea = {leg: statistics.mean([cm[leg][(wl, c)]["median_agg_tok_s"] for wl in PRIMARY]) for leg in ("a1", "b1", "b2", "a2")}
        ms_legs = {}
        for leg in ("a1", "b1", "b2", "a2"):
            vals = [te[leg].get(f"{wl}_c{c}", {}).get("median_ms_per_win") for wl in PRIMARY]
            ms_legs[leg] = statistics.mean(vals) if all(v is not None for v in vals) else None
        sa_m = statistics.mean([p_a["a1"], p_a["a2"]])
        sb_m = statistics.mean([p_a["b1"], p_a["b2"]])
        ea_m = statistics.mean([ea["a1"], ea["a2"]])
        eb_m = statistics.mean([ea["b1"], ea["b2"]])
        ms_ok = all(ms_legs[k] is not None for k in ms_legs)
        ma_m = statistics.mean([ms_legs["a1"], ms_legs["a2"]]) if ms_ok else None
        mb_m = statistics.mean([ms_legs["b1"], ms_legs["b2"]]) if ms_ok else None
        primary_summary[f"c{c}"] = {
            "primary_stream_a1_b1_b2_a2": [round(p_a["a1"], 2), round(p_a["b1"], 2), round(p_a["b2"], 2), round(p_a["a2"], 2)],
            "primary_stream_a_mean": round(sa_m, 2),
            "primary_stream_b_mean": round(sb_m, 2),
            "primary_stream_delta_pct": pct(sa_m, sb_m),
            "primary_stream_sep_up": min(p_a["b1"], p_a["b2"]) > max(p_a["a1"], p_a["a2"]),
            "primary_e2e_a_mean": round(ea_m, 2),
            "primary_e2e_b_mean": round(eb_m, 2),
            "primary_e2e_delta_pct": pct(ea_m, eb_m),
            "primary_e2e_sep_up": min(ea["b1"], ea["b2"]) > max(ea["a1"], ea["a2"]),
            "primary_ms_win_a_mean": round(ma_m, 3) if ms_ok else None,
            "primary_ms_win_b_mean": round(mb_m, 3) if ms_ok else None,
            "primary_win_rate_delta_pct": round((ma_m / mb_m - 1.0) * 100.0, 2) if ms_ok else None,
            "primary_ms_win_sep_better": (max(ms_legs["b1"], ms_legs["b2"]) < min(ms_legs["a1"], ms_legs["a2"])) if ms_ok else None,
        }

    hygiene = {}
    for leg in ("a1", "b1", "b2", "a2"):
        rec, ls = arms[leg]
        valid = sum(1 for c in rec.get("cells", []) if c.get("valid", True))
        total = len(rec.get("cells", []))
        hygiene[f"{mode}_{leg}"] = {
            "side": ls["side"],
            "commit": ls["commit"],
            "valid_cells": f"{valid}/{total}",
            "ready_s": ls["ready_s"],
            "peak_rss_mib": ls["peak_rss_mib"],
            "min_memavail_mib": ls["min_memavail_mib"],
            "pswpout_delta": ls["vmstat_delta"].get("pswpout", 0),
            "bwait_count": ls["telemetry"].get("bwait_count", 0),
            "q80p_ignored": ls["telemetry"].get("q80p_ignored"),
        }

    return {"per_workload": per_wl, "primary_prose_code_conv": primary_summary, "hygiene": hygiene}


def main() -> None:
    out = {}
    for mode in ("df2", "plain"):
        res = analyze_mode(mode)
        if res is not None:
            out[mode] = res
    (I / "abba_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
