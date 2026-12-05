#!/usr/bin/env python3
"""Aggregate Item #264 cold ABBA receipts on DGX Spark #4 (GB10 sm_121a).

Judges GB10 concurrency on:
  - per-stream decode (median_stream_tok_s, mean of code+structured)
  - verify-window latency (mean_ms_per_win from engine/server logs, win-rate delta)
  - E2E aggregate (median_agg_tok_s, mean of code+structured)
Never uses bimodal median_agg_decode_tok_s for verdicts.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path


def load_arm(arm_dir: Path) -> dict:
    rec = json.loads((arm_dir / "receipt.json").read_text())
    leg = json.loads((arm_dir / "leg_summary.json").read_text())
    cells = {}
    for cell in rec.get("cells", []):
        wl = cell["workload"]
        c = int(cell["concurrency"])
        cells[(wl, c)] = cell
    return {"receipt": rec, "leg": leg, "cells": cells}


def pct(a: float | None, b: float | None) -> float | None:
    if a is None or b is None or a == 0:
        return None
    return round((b - a) / a * 100.0, 3)


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "item264"
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "abba_summary.json"
    abba = root / "abba"

    summary = {"arms": {}, "modes": {}}
    for mode in ("df2", "plain"):
        arms = {}
        for leg in ("a1", "b1", "b2", "a2"):
            d = abba / f"{mode}_{leg}"
            if not (d / "receipt.json").exists():
                continue
            arms[leg] = load_arm(d)
            lg = arms[leg]["leg"]
            rc = arms[leg]["receipt"]
            valid_cells = sum(1 for c in rc.get("cells", []) if c.get("valid"))
            total_cells = len(rc.get("cells", []))
            summary["arms"][f"{mode}_{leg}"] = {
                "side": lg["side"],
                "binary_sha256": lg["binary_sha256"],
                "exp": lg["exp"],
                "rc": lg["rc"],
                "ready_s": lg["ready_s"],
                "valid_cells": f"{valid_cells}/{total_cells}",
                "peak_rss_mib": lg["peak_rss_mib"],
                "min_memavail_mib": lg["min_memavail_mib"],
                "pswpout_delta": (lg.get("vmstat_delta") or {}).get("pswpout"),
                "q80p_ignored": (lg.get("telemetry") or {}).get("q80p_ignored"),
                "bwait_count": (lg.get("telemetry") or {}).get("bwait_count"),
                "expert_cache_slots": (lg.get("telemetry") or {}).get("expert_cache_slots"),
                "cuda0_free_mib": (lg.get("telemetry") or {}).get("cuda0_free_mib"),
            }
        if len(arms) < 4:
            continue
        mode_res = {}
        for c in (1, 4, 8):
            wls = ("code", "structured")
            stream_legs = {}
            e2e_legs = {}
            mw_legs = {}
            dl_legs = {}
            acc_legs = {}
            wl_detail = {}
            for wl in wls:
                wl_detail[wl] = {}
                for leg in ("a1", "b1", "b2", "a2"):
                    cell = arms[leg]["cells"][(wl, c)]
                    tcell = (arms[leg]["leg"].get("telemetry") or {}).get("by_cell", {}).get(f"{wl}_c{c}", {})
                    wl_detail[wl][leg] = {
                        "stream_tok_s": cell.get("median_stream_tok_s"),
                        "e2e_agg_tok_s": cell.get("median_agg_tok_s"),
                        "prompt_tokens": cell.get("prompt_tokens"),
                        "prompt_tokens_ok": cell.get("prompt_tokens_ok"),
                        "valid": cell.get("valid"),
                        "ms_per_win": tcell.get("mean_ms_per_win"),
                        "dl": tcell.get("mean_dl"),
                        "acc_pct": tcell.get("mean_acc_pct"),
                        "engine_tps": tcell.get("mean_engine_tps"),
                    }
            for leg in ("a1", "b1", "b2", "a2"):
                stream_legs[leg] = round(statistics.mean(wl_detail[w][leg]["stream_tok_s"] for w in wls), 4)
                e2e_legs[leg] = round(statistics.mean(wl_detail[w][leg]["e2e_agg_tok_s"] for w in wls), 4)
                mws = [wl_detail[w][leg]["ms_per_win"] for w in wls if wl_detail[w][leg]["ms_per_win"] is not None]
                mw_legs[leg] = round(statistics.mean(mws), 4) if mws else None
                dls = [wl_detail[w][leg]["dl"] for w in wls if wl_detail[w][leg]["dl"] is not None]
                dl_legs[leg] = round(statistics.mean(dls), 4) if dls else None
                accs = [wl_detail[w][leg]["acc_pct"] for w in wls if wl_detail[w][leg]["acc_pct"] is not None]
                acc_legs[leg] = round(statistics.mean(accs), 3) if accs else None

            mean_a_s = round(statistics.mean([stream_legs["a1"], stream_legs["a2"]]), 4)
            mean_b_s = round(statistics.mean([stream_legs["b1"], stream_legs["b2"]]), 4)
            max_a_s = max(stream_legs["a1"], stream_legs["a2"])
            min_a_s = min(stream_legs["a1"], stream_legs["a2"])
            a_spread_s = round((max_a_s - min_a_s) / mean_a_s * 100.0, 3) if mean_a_s else None

            mean_a_e2e = round(statistics.mean([e2e_legs["a1"], e2e_legs["a2"]]), 4)
            mean_b_e2e = round(statistics.mean([e2e_legs["b1"], e2e_legs["b2"]]), 4)

            mw_a_vals = [mw_legs["a1"], mw_legs["a2"]]
            mw_b_vals = [mw_legs["b1"], mw_legs["b2"]]
            mean_a_mw = round(statistics.mean(mw_a_vals), 4) if all(v is not None for v in mw_a_vals) else None
            mean_b_mw = round(statistics.mean(mw_b_vals), 4) if all(v is not None for v in mw_b_vals) else None
            win_rate_delta = round((mean_a_mw / mean_b_mw - 1.0) * 100.0, 3) if (mean_a_mw and mean_b_mw) else None

            mode_res[f"c{c}"] = {
                "stream_legs": stream_legs,
                "stream_base_mean": mean_a_s,
                "stream_pair_mean": mean_b_s,
                "stream_delta_pct": pct(mean_a_s, mean_b_s),
                "stream_delta_vs_best_a_pct": pct(max_a_s, mean_b_s),
                "stream_a_spread_pct": a_spread_s,
                "stream_b_gt_max_a": sum(1 for k in ("b1", "b2") if stream_legs[k] > max_a_s),
                "stream_b_lt_min_a": sum(1 for k in ("b1", "b2") if stream_legs[k] < min_a_s),
                "stream_sep_win": min(stream_legs["b1"], stream_legs["b2"]) > max_a_s,
                "e2e_legs": e2e_legs,
                "e2e_base_mean": mean_a_e2e,
                "e2e_pair_mean": mean_b_e2e,
                "e2e_delta_pct": pct(mean_a_e2e, mean_b_e2e),
                "e2e_sep_win": min(e2e_legs["b1"], e2e_legs["b2"]) > max(e2e_legs["a1"], e2e_legs["a2"]),
                "ms_win_legs": mw_legs,
                "ms_win_base_mean": mean_a_mw,
                "ms_win_pair_mean": mean_b_mw,
                "ms_win_delta_pct": pct(mean_a_mw, mean_b_mw),
                "win_rate_delta_pct": win_rate_delta,
                "ms_win_sep_win": (max(mw_b_vals) < min(mw_a_vals)) if (mean_a_mw and mean_b_mw) else None,
                "dl_legs": dl_legs,
                "acc_legs": acc_legs,
                "workloads": wl_detail,
            }
        summary["modes"][mode] = mode_res

    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
