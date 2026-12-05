#!/usr/bin/env python3
"""Internal run ABBA summarizer (A = RC2 6278d542, B = cea5baa9; A = mean(A1,A2), B = mean(B1,B2)).

Metrics: per-stream decode (median_stream_tok_s), E2E aggregate (median_agg_tok_s), server ms/win; never the bimodal
median_agg_decode_tok_s. Cells: 8K --profile qualify c=1,4,8 and DecodeBench-matched short c=4, for modes df2 and plain.

Owner directive (per-workload gating): prose, code, conv and structured are reported and gated SEPARATELY.
Per (mode, cell, workload, metric in {stream, agg}):
  REGRESSION  delta < -1.0% and separated worse (max(B) < min(A))
  FLAG        delta < -1.0% (not separated), or separated worse at any size
A workload fails its gate on any REGRESSION. prose/conv regressions are never averaged away.
"""
import json, statistics as st, sys
from pathlib import Path

root = Path(sys.argv[1]); abba = root / "abba"
mean = lambda xs: round(st.mean(xs), 4) if xs else None
LEGS = ("a1", "b1", "b2", "a2")
WLS = ("prose", "code", "conv", "structured")
GUARD = 1.0


def load(mode):
    arms = {}
    for leg in LEGS:
        n = f"{mode}_{leg}"; d = abba / n
        mk = d / f"{n}.min_kib"
        arms[leg] = {"rec": json.loads((d / "receipt.json").read_text()),
                     "short": json.loads((d / "receipt_short.json").read_text()),
                     "ls": json.loads((d / "leg_summary.json").read_text()),
                     "min_kib": int(mk.read_text()) if mk.exists() else None}
    return arms


def judge(A, B, lower_better=False):
    a, b = st.mean(A), st.mean(B)
    d = ((a / b - 1) if lower_better else (b / a - 1)) * 100
    if lower_better:
        sep_b, sep_w = max(B) < min(A), min(B) > max(A)
    else:
        sep_b, sep_w = min(B) > max(A), max(B) < min(A)
    status = "REGRESSION" if (d < -GUARD and sep_w) else ("FLAG" if (d < -GUARD or sep_w) else "OK")
    return {"base": round(a, 3), "cand": round(b, 3), "delta_pct": round(d, 2), "sep_better": sep_b, "sep_worse": sep_w,
            "a_runs": [round(x, 3) for x in A], "b_runs": [round(x, 3) for x in B], "status": status}


def cell(arms, kind, c):
    row = {"per_arm": {}}
    for leg, a in arms.items():
        rec, ctx, tkey = (a["rec"], 8192, "telemetry") if kind == "8k" else (a["short"], None, "telemetry_short")
        cs = [x for x in rec["cells"] if x["concurrency"] == c and (ctx is None or x["ctx"] == ctx)]
        bc = a["ls"][tkey]["by_cell"]
        g = lambda x, k: bc.get(f"{x['workload']}_c{c}", {}).get(k)
        row["per_arm"][leg] = {
            "stream": mean([x["median_stream_tok_s"] for x in cs]), "agg": mean([x["median_agg_tok_s"] for x in cs]),
            "ms_win": mean([g(x, "mean_ms_per_win") for x in cs if g(x, "mean_ms_per_win") is not None]),
            "valid": sum(1 for x in cs if x["valid"]), "n": len(cs),
            "by_workload": {x["workload"]: {"stream": x["median_stream_tok_s"], "agg": x["median_agg_tok_s"],
                                            "ms_win": g(x, "mean_ms_per_win"), "dl": g(x, "mean_dl"), "acc": g(x, "mean_acc_pct")} for x in cs},
        }
    pa = row["per_arm"]
    for k in ("stream", "agg", "ms_win"):
        A = [pa["a1"][k], pa["a2"][k]]; B = [pa["b1"][k], pa["b2"][k]]
        if None not in A + B:
            row[k] = judge(A, B, lower_better=(k == "ms_win"))
    pw = {}
    for wl in WLS:
        if not all(wl in pa[l]["by_workload"] for l in LEGS):
            continue
        d = {}
        for k in ("stream", "agg", "ms_win"):
            A = [pa[l]["by_workload"][wl][k] for l in ("a1", "a2")]; B = [pa[l]["by_workload"][wl][k] for l in ("b1", "b2")]
            if None not in A + B:
                d[k] = judge(A, B, lower_better=(k == "ms_win"))
        d["dl"] = {"a": [pa[l]["by_workload"][wl]["dl"] for l in ("a1", "a2")], "b": [pa[l]["by_workload"][wl]["dl"] for l in ("b1", "b2")]}
        d["gate"] = "REGRESSION" if any(d[k]["status"] == "REGRESSION" for k in ("stream", "agg") if k in d) else \
                    ("FLAG" if any(d[k]["status"] == "FLAG" for k in ("stream", "agg") if k in d) else "OK")
        pw[wl] = d
    row["per_workload"] = pw
    return row


out = {"protocol": "cold A1->B1->B2->A2 per mode (df2: --spec 8 --dflash2; plain: --spec 0); 8K --profile qualify "
                   "(8192 calibrated, prose/code/conv/structured, 400 tok, 3 reps) c=1,4,8 + DecodeBench-matched short "
                   "(ctx 128, prose/code/conv, 400 tok, 3 reps) c=4; --max-running 8",
       "gate_rule": __doc__.split("Owner directive")[1].strip(), "modes": {}}
for mode in ("df2", "plain"):
    if not (abba / f"{mode}_a2" / "leg_summary.json").exists():
        continue
    arms = load(mode)
    cells = {f"8k_c{c}": cell(arms, "8k", c) for c in (1, 4, 8)}
    cells["short_c4"] = cell(arms, "short", 4)
    hyg = {leg: {"commit": a["ls"]["commit"], "sha": a["ls"]["binary_sha256"][:8], "rc": a["ls"]["rc"],
                 "peak_rss_mib": a["ls"]["peak_rss_mib"], "min_memavail_mib": a["ls"]["min_memavail_mib"],
                 "pswpout": a["ls"]["vmstat_delta"].get("pswpout"),
                 "rows_8k": f"{a['ls']['telemetry']['timed_rows_parsed']}/{a['ls']['telemetry']['timed_rows_expected']}",
                 "rows_short": f"{a['ls']['telemetry_short']['timed_rows_parsed']}/{a['ls']['telemetry_short']['timed_rows_expected']}",
                 "valid_cells": sum(1 for x in a["rec"]["cells"] + a["short"]["cells"] if x["valid"]),
                 "total_cells": len(a["rec"]["cells"]) + len(a["short"]["cells"]),
                 "clocks": a["rec"].get("clocks")} for leg, a in arms.items()}
    wg = {wl: max((cells[cn]["per_workload"][wl]["gate"] for cn in cells if wl in cells[cn]["per_workload"]),
                  key=["OK", "FLAG", "REGRESSION"].index, default="n/a") for wl in WLS}
    out["modes"][mode] = {"cells": cells, "arms": hyg, "workload_gate": wg}

out["workload_gate"] = {wl: max((m["workload_gate"][wl] for m in out["modes"].values() if m["workload_gate"][wl] != "n/a"),
                                key=["OK", "FLAG", "REGRESSION"].index, default="n/a") for wl in WLS}
(root / "abba_summary.json").write_text(json.dumps(out, indent=2) + "\n")
for mode, m in out["modes"].items():
    print(f"== {mode}")
    for name, r in m["cells"].items():
        s, g, w = r["stream"], r["agg"], r.get("ms_win")
        print(f"  {name:9} stream {s['base']:.2f}->{s['cand']:.2f} {s['delta_pct']:+.2f}% [{s['status']}{' sep+' if s['sep_better'] else ''}] | "
              f"E2E {g['base']:.2f}->{g['cand']:.2f} {g['delta_pct']:+.2f}% [{g['status']}{' sep+' if g['sep_better'] else ''}] | "
              f"ms/win {w['base'] if w else '-'}->{w['cand'] if w else '-'} {w['delta_pct'] if w else '-'}%")
        for wl, v in r["per_workload"].items():
            print(f"      {wl:10} stream {v['stream']['base']:.2f}->{v['stream']['cand']:.2f} {v['stream']['delta_pct']:+.2f}% "
                  f"E2E {v['agg']['delta_pct']:+.2f}% ms/win {v.get('ms_win', {}).get('delta_pct', '-')}% dl {v['dl']['a']}->{v['dl']['b']} => {v['gate']}")
    for leg, h in m["arms"].items():
        print("    ", leg, h)
    print("  workload gate:", m["workload_gate"])
print("OVERALL workload gate:", out["workload_gate"])
