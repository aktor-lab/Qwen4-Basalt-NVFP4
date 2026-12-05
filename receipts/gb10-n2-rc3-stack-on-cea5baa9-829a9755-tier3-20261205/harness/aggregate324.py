#!/usr/bin/env python3
"""Internal run Tier-3 qualify aggregate: cold bracket A1 -> B1 -> B2 -> A2 per mode (df2, plain).
B = RC3 GB10 stack 829a9755 (cea5baa9 + 23f161be delta + 736b4dec delta), A = public cea5baa9. Per workload (prose/code/conv/structured, never composite)
x concurrency: per-stream decode, E2E aggregate and aggregate-decode tok/s; delta vs mean(A1,A2) and vs mean(R1,R2),
separation = min(B) > max(ref) / max(B) < min(ref). Owner gate: prose/conv separated regression > 2% (stream or E2E)
vs public cea5baa9 => REJECT as default path. Lasse (Maxrio9) & Niklas Lenz (Nipale-ai), equal collaborators."""
import json, statistics, sys
from pathlib import Path

root, out = Path(sys.argv[1]), Path(sys.argv[2])
WL = ["prose", "code", "conv", "structured"]
METRICS = {"stream": "median_stream_tok_s", "e2e_agg": "median_agg_tok_s", "agg_decode": "median_agg_decode_tok_s"}
LEGS = {"A": ["A1", "A2"], "B": ["B1", "B2"]}
res = {"order": "A1 B1 B2 A2 (each leg: df2 server then plain server)", "modes": {}}
regress, owner_flags = [], []
for mode in ("df2", "plain"):
    cells = {}
    for side, legs in LEGS.items():
        for leg in legs:
            p = root / f"{mode}_{leg}" / "receipt.json"
            if not p.exists():
                continue
            for c in json.loads(p.read_text())["cells"]:
                cells[(leg, c["workload"], int(c["concurrency"]))] = c
    concs = sorted({k[2] for k in cells})
    table = {}
    for wl in WL:
        for c in concs:
            row = {}
            for mk, key in METRICS.items():
                v = {leg: cells.get((leg, wl, c), {}).get(key) for legs in LEGS.values() for leg in legs}
                ent = {"legs": v}
                b = [v["B1"], v["B2"]]
                if any(x is None for x in b):
                    ent["missing"] = True; row[mk] = ent; continue
                bm = statistics.mean(b); ent["B_mean"] = round(bm, 3); ent["B_spread_pct"] = round(100 * abs(b[0] - b[1]) / bm, 2)
                for ref in ("A",):
                    r = [v[l] for l in LEGS[ref]]
                    if any(x is None for x in r):
                        continue
                    rm = statistics.mean(r)
                    sep = "above" if min(b) > max(r) else ("below" if max(b) < min(r) else "no")
                    ent[f"{ref}_mean"] = round(rm, 3)
                    ent[f"{ref}_spread_pct"] = round(100 * abs(r[0] - r[1]) / rm, 2)
                    ent[f"delta_vs_{ref}_pct"] = round(100 * (bm - rm) / rm, 2)
                    ent[f"sep_vs_{ref}"] = sep
                    if mk in ("stream", "e2e_agg") and sep == "below" and ent[f"delta_vs_{ref}_pct"] < -2.0:
                        tag = f"{mode}:{wl}_c{c}:{mk}:vs_{ref}:{ent[f'delta_vs_{ref}_pct']}%"
                        regress.append(tag)
                        if wl in ("prose", "conv"):
                            owner_flags.append(tag)
                row[mk] = ent
            row["prompt_tokens"] = {leg: cells.get((leg, wl, c), {}).get("median_prompt_tokens") for legs in LEGS.values() for leg in legs}
            table[f"{wl}_c{c}"] = row
    res["modes"][mode] = {"concurrency": concs, "cells": table}
res["separated_regressions_gt2pct"] = regress
res["owner_gate_prose_conv_flags"] = owner_flags
res["owner_gate"] = "FLAG" if owner_flags else "PASS"
out.write_text(json.dumps(res, indent=1) + "\n")
for mode, m in res["modes"].items():
    for k, r in m["cells"].items():
        s, e = r["stream"], r["e2e_agg"]
        print(f"{mode:5s} {k:15s} stream A={s.get('A_mean')} B={s.get('B_mean')} dA={s.get('delta_vs_A_pct')}%({s.get('sep_vs_A')}) | e2e A={e.get('A_mean')} B={e.get('B_mean')} dA={e.get('delta_vs_A_pct')}%({e.get('sep_vs_A')})")
print("SEPARATED_REGRESSIONS", regress)
print("OWNER_GATE", res["owner_gate"], owner_flags)
