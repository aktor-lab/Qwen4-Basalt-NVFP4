#!/usr/bin/env python3
"""Item #292 per-lever, per-workload ABBA analysis (Lasse/Maxrio9 & Niklas Lenz/Nipale-ai). Raw per-cell deltas, no projections.
Per panel (spec8, spec0) the A arm = mean of legs 1_A, 8_A; arm X = mean of its two legs (k_X, 9-k_X).
Default-path gate per lever (card rule): REJECT if prose or conv regresses (delta < -1.0%) at any c in either mode on
per-stream decode or E2E aggregate tok/s. 'sep' = both arm legs outside the A bracket on the same side."""
import json, os, statistics, sys
from pathlib import Path
ROOT = Path(os.environ.get("ITEM292_ROOT", "/home/lasse/qwen4-work/item292-cr1-160sm-59d80849")) / "speed"
METRICS = ["median_stream_tok_s", "median_agg_tok_s", "median_ttft_s", "median_agg_decode_tok_s"]
GATED_WL = ("prose", "conv")
GATED_METRICS = ("median_stream_tok_s", "median_agg_tok_s")
LIMIT = -1.0
ARMS = ["B1", "B2", "B12"]
out = {"rule": "per lever: reject default-path if prose|conv per-stream or E2E agg delta < -1.0% at any c (spec0 or spec8)",
       "gate": {a: {"violations": [], "wins": []} for a in ARMS}, "panels": {}}
for panel in ("spec8", "spec0"):
    pdir = ROOT / panel
    legs = {}
    for d in sorted(pdir.iterdir()) if pdir.exists() else []:
        if (d / "receipt.json").exists():
            legs[d.name] = json.loads((d / "receipt.json").read_text())
    if len(legs) < 8:
        out["panels"][panel] = {"incomplete": sorted(legs)}
        for a in ARMS:
            out["gate"][a]["violations"].append(f"{panel}: incomplete legs {sorted(legs)}")
        continue
    meta = {l: json.loads((pdir / l / "leg_done.json").read_text()) for l in legs}
    by_arm = {}
    for l in sorted(legs):
        by_arm.setdefault(l.split("_", 1)[1], []).append(l)
    first = legs[by_arm["A"][0]]
    wls = sorted({c["workload"] for c in first["cells"]})
    conc = sorted({c["concurrency"] for c in first["cells"]})
    cells = {}
    for wl in wls:
        for c in conc:
            res = {}
            for m in METRICS:
                vals = {}
                drift = {}
                for l, r in legs.items():
                    cs = [x for x in r["cells"] if x["concurrency"] == c and x["workload"] == wl]
                    vals[l] = cs[0].get(m) if cs else None
                    if cs and not cs[0].get("valid", True):
                        drift[l] = cs[0].get("prompt_token_drift_pct")
                if any(v is None for v in vals.values()):
                    res[m] = {"invalid": vals}
                    continue
                a = [vals[l] for l in by_arm["A"]]
                ma = statistics.mean(a)
                ent = {"A_legs": [round(x, 3) for x in a], "A_mean": round(ma, 3),
                       "A_spread_pct": round(100 * (max(a) - min(a)) / ma, 2), "arms": {}}
                for arm in ARMS:
                    b = [vals[l] for l in by_arm[arm]]
                    mb = statistics.mean(b)
                    d = round(100 * (mb / ma - 1), 2)
                    sep = "up" if all(x > max(a) for x in b) else ("down" if all(x < min(a) for x in b) else "")
                    ent["arms"][arm] = {"legs": [round(x, 3) for x in b], "mean": round(mb, 3), "delta_pct": d, "sep": sep}
                    if m in GATED_METRICS:
                        tag = f"{panel} {wl} c={c} {m}: {d:+.2f}%{' sep' if sep else ''}"
                        if wl in GATED_WL and d < LIMIT:
                            out["gate"][arm]["violations"].append(tag)
                        if d >= 1.0 and sep == "up":
                            out["gate"][arm]["wins"].append(tag)
                res[m] = ent
                if drift:
                    same = len(set(drift.values())) == 1 and len(drift) == len(legs)
                    res["drift_flag"] = {"legs": drift, "identical_on_all_legs": same}
                    if not same and wl in GATED_WL:
                        for arm in ARMS:
                            out["gate"][arm]["violations"].append(f"{panel} {wl} c={c}: non-identical prompt drift {drift}")
            cells[f"{wl}|c{c}"] = res
    def _res(l):
        r = meta[l]["residency"]
        if r["min_expert_cache_slots"] is not None:
            return f"slots {r['min_expert_cache_slots']}-{r['max_expert_cache_slots']} cpu {r['max_cpu_experts_per_layer']}"
        # engine.log capture can be empty (shared ~/.cache/basalt/<hash>/engine.log); fall back to the server's own marker
        srv = (pdir / l / "server.log").read_text(errors="replace")
        return "all resident (server.log)" if "every expert is resident" in srv else "UNKNOWN"
    res_by_leg = {l: _res(l) for l in legs}
    res_sig = {("all" if ("10240-10240 cpu 0.0" in v or v.startswith("all resident")) else v) for v in res_by_leg.values()}
    out["panels"][panel] = {"legs": by_arm, "board": {l: meta[l]["board"] for l in legs},
                            "residency": res_by_leg, "cells": cells}
    if len(res_sig) != 1:
        for arm in ARMS:
            out["gate"][arm]["violations"].append(f"{panel}: residency differs across legs {sorted(res_sig)}")
for arm in ARMS:
    g = out["gate"][arm]
    g["verdict"] = "REJECT_DEFAULT_PATH" if g["violations"] else ("KEEP_CONDITIONAL" if g["wins"] else "NEUTRAL")
json.dump(out, sys.stdout, indent=1)
