#!/usr/bin/env python3
"""Internal run ABBA summarizer: per-stream decode, E2E agg, ms/win (A=mean(A1,A2), B=mean(B1,B2)); never bimodal median_agg_decode_tok_s.
Cells: 8K qualify DFlash2 c=1,4,8 (receipt.json, telemetry) and DecodeBench-matched short c=4 (receipt_short.json, telemetry_short)."""
import json, statistics as st, sys
from pathlib import Path

root = Path(sys.argv[1]); abba = root / "abba"
mean = lambda xs: round(st.mean(xs), 4) if xs else None
LEGS = ("a1", "b1", "b2", "a2")
arms = {}
for leg in LEGS:
    n = f"df2_{leg}"
    mk = abba / n / f"{n}.min_kib"
    arms[leg] = {"rec": json.loads((abba / n / "receipt.json").read_text()),
                 "short": json.loads((abba / n / "receipt_short.json").read_text()),
                 "ls": json.loads((abba / n / "leg_summary.json").read_text()),
                 "min_kib": int(mk.read_text()) if mk.exists() else None}


def cell(kind, c):
    row = {"per_arm": {}}
    for leg, a in arms.items():
        rec, ctx, tkey = (a["rec"], 8192, "telemetry") if kind == "8k" else (a["short"], None, "telemetry_short")
        cs = [x for x in rec["cells"] if x["concurrency"] == c and (ctx is None or x["ctx"] == ctx)]
        bc = a["ls"][tkey]["by_cell"]
        row["per_arm"][leg] = {
            "stream": mean([x["median_stream_tok_s"] for x in cs]),
            "agg": mean([x["median_agg_tok_s"] for x in cs]),
            "ms_win": mean([bc[f"{x['workload']}_c{c}"]["mean_ms_per_win"] for x in cs if f"{x['workload']}_c{c}" in bc]),
            "dl": mean([bc[f"{x['workload']}_c{c}"]["mean_dl"] for x in cs if bc.get(f"{x['workload']}_c{c}", {}).get("mean_dl") is not None]),
            "valid": sum(1 for x in cs if x["valid"]), "n": len(cs),
            "by_workload": {x["workload"]: {"stream": x["median_stream_tok_s"], "agg": x["median_agg_tok_s"],
                                            "ms_win": bc.get(f"{x['workload']}_c{c}", {}).get("mean_ms_per_win"),
                                            "dl": bc.get(f"{x['workload']}_c{c}", {}).get("mean_dl"),
                                            "acc": bc.get(f"{x['workload']}_c{c}", {}).get("mean_acc_pct")} for x in cs},
        }
    pa = row["per_arm"]
    for k in ("stream", "agg", "ms_win"):
        A = [pa["a1"][k], pa["a2"][k]]; B = [pa["b1"][k], pa["b2"][k]]
        if None in A + B:
            continue
        a, b = st.mean(A), st.mean(B)
        delta = ((a / b - 1) if k == "ms_win" else (b / a - 1)) * 100  # win-rate delta for ms_win
        sep = (min(B) > max(A)) if k != "ms_win" else (max(B) < min(A))
        sep_worse = (max(B) < min(A)) if k != "ms_win" else (min(B) > max(A))
        row[k] = {"base": round(a, 3), "cand": round(b, 3), "delta_pct": round(delta, 2), "sep_better": sep, "sep_worse": sep_worse,
                  "a_spread_pct": round(abs(A[0] - A[1]) / a * 100, 2)}
    # Internal run owner directive: gate on unweighted mean of free-form (prose, code) per-workload medians,
    # with a 1% regression guard on prose and code; structured is informational only.
    pw = {}
    for wl in ("code", "prose", "structured"):
        if not all(wl in pa[l]["by_workload"] for l in LEGS):
            continue
        d = {}
        for k in ("stream", "agg"):
            A = [pa[l]["by_workload"][wl][k] for l in ("a1", "a2")]; B = [pa[l]["by_workload"][wl][k] for l in ("b1", "b2")]
            d[k] = {"base": round(st.mean(A), 3), "cand": round(st.mean(B), 3), "delta_pct": round((st.mean(B) / st.mean(A) - 1) * 100, 2),
                    "sep_better": min(B) > max(A), "sep_worse": max(B) < min(A)}
        pw[wl] = d
    row["per_workload"] = pw
    ff = [w for w in ("prose", "code") if w in pw]
    gate = {}
    for k in ("stream", "agg"):
        A = [st.mean(pa[l]["by_workload"][w][k] for w in ff) for l in ("a1", "a2")]
        B = [st.mean(pa[l]["by_workload"][w][k] for w in ff) for l in ("b1", "b2")]
        gate[k] = {"base": round(st.mean(A), 3), "cand": round(st.mean(B), 3), "delta_pct": round((st.mean(B) / st.mean(A) - 1) * 100, 2),
                   "sep_better": min(B) > max(A), "sep_worse": max(B) < min(A)}
    gate["guard_ok"] = all(pw[w][k]["delta_pct"] > -1.0 for w in ff for k in ("stream", "agg"))
    gate["workloads"] = ff
    row["freeform_gate"] = gate
    return row


out = {"protocol": "cold A1->B1->B2->A2 DFlash2; 8K --profile qualify (8192 calibrated, code/prose/structured, 400 tok, 3 reps) c=1,4,8 "
                   "+ DecodeBench-matched short (ctx 128, code/prose, 400 tok, 3 reps) c=4",
       "cells": {f"8k_c{c}": cell("8k", c) for c in (1, 4, 8)}}
out["cells"]["short_c4"] = cell("short", 4)
out["arms"] = {leg: {"commit": a["ls"]["commit"], "sha": a["ls"]["binary_sha256"][:8], "rc": a["ls"]["rc"],
                     "peak_rss_mib": a["ls"]["peak_rss_mib"], "min_memavail_mib": a["ls"]["min_memavail_mib"],
                     "pswpout": a["ls"]["vmstat_delta"].get("pswpout"),
                     "rows_8k": f"{a['ls']['telemetry']['timed_rows_parsed']}/{a['ls']['telemetry']['timed_rows_expected']}",
                     "rows_short": f"{a['ls']['telemetry_short']['timed_rows_parsed']}/{a['ls']['telemetry_short']['timed_rows_expected']}",
                     "valid_cells": sum(1 for x in a["rec"]["cells"] + a["short"]["cells"] if x["valid"]),
                     "total_cells": len(a["rec"]["cells"]) + len(a["short"]["cells"]),
                     "clocks": a["rec"].get("clocks")} for leg, a in arms.items()}
(root / "abba_summary.json").write_text(json.dumps(out, indent=2) + "\n")
for name, r in out["cells"].items():
    pa = r["per_arm"]; s = r["stream"]; g = r["agg"]; w = r.get("ms_win")
    print(f"{name:9} stream A1/B1/B2/A2 {'/'.join(f'{pa[l][chr(115)+chr(116)+chr(114)+chr(101)+chr(97)+chr(109)]:.2f}' for l in LEGS)} "
          f"{s['base']:.2f}->{s['cand']:.2f} {s['delta_pct']:+.2f}% sep={s['sep_better']} worse={s['sep_worse']} | "
          f"agg {'/'.join(f'{pa[l][chr(97)+chr(103)+chr(103)]:.2f}' for l in LEGS)} {g['base']:.2f}->{g['cand']:.2f} {g['delta_pct']:+.2f}% sep={g['sep_better']} | "
          f"ms/win {w['base'] if w else '-'}->{w['cand'] if w else '-'} {w['delta_pct'] if w else '-'}% sep={w['sep_better'] if w else '-'} | dl {[pa[l]['dl'] for l in LEGS]}")
for leg, h in out["arms"].items():
    print("  ", leg, h)
for name, r in out["cells"].items():
    g = r["freeform_gate"]
    print(f"{name:9} FREEFORM(prose,code) stream {g['stream']['base']}->{g['stream']['cand']} {g['stream']['delta_pct']:+.2f}% sep={g['stream']['sep_better']} | "
          f"agg {g['agg']['base']}->{g['agg']['cand']} {g['agg']['delta_pct']:+.2f}% sep={g['agg']['sep_better']} | guard_ok={g['guard_ok']} | "
          + " ".join(f"{w}: s{v['stream']['delta_pct']:+.2f}% a{v['agg']['delta_pct']:+.2f}%" for w, v in r["per_workload"].items()))
