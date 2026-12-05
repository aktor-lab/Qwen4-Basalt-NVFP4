#!/usr/bin/env python3
"""Internal run A1->B->A2 summary (equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai))."""
import json, statistics, sys
from pathlib import Path
sp = Path(sys.argv[1])
LEGS = ["A1", "B1", "A2"]
CONCS = [1, 4, 8, 16, 32]
WLS = ["code", "structured"]
out = {"legs": {}, "cells": {}}
for leg in LEGS:
    d = sp / f"df2-8k-{leg}"
    r = json.loads((d / "receipt.json").read_text())
    ld = json.loads((d / "leg_done.json").read_text())
    rows = ld["telemetry_rows"]
    exp = 2 * sum(c * 2 for c in CONCS)
    assert len(rows) == exp, (leg, len(rows), exp)
    it = iter(rows)
    srv = {}
    for wl in WLS:
        for c in CONCS:
            grp = [next(it) for _ in range(c * 2)]
            srv[(wl, c)] = grp
    out["legs"][leg] = {"board": ld["board"], "residency": ld["residency"], "receipt_peak_vram_mib": r["peak_vram_mib"],
                        "all_valid": all(x["valid"] for x in r["cells"]), "max_drift_pct": max(x["prompt_token_drift_pct"] for x in r["cells"])}
    for c in CONCS:
        cells = [x for x in r["cells"] if x["concurrency"] == c]
        g = srv[("code", c)] + srv[("structured", c)]
        ent = {
            "http_stream_x_c": statistics.mean(x["median_stream_tok_s"] for x in cells) * c,
            "http_e2e": statistics.mean(x["median_agg_tok_s"] for x in cells),
            "srv_decode_per_stream": statistics.mean(x["tps"] for x in g),
            "srv_decode_agg": statistics.mean(x["tps"] for x in g) * c,
            "srv_acc_pct": statistics.mean(x["acc_pct"] for x in g if x["acc_pct"] is not None),
            "srv_dl": statistics.mean(x["dl"] for x in g if x["dl"] is not None),
            "srv_ms_per_win": statistics.mean(x["ms_per_win"] for x in g),
        }
        out["cells"].setdefault(str(c), {})[leg] = {k: round(v, 3) for k, v in ent.items()}
for c, legs in out["cells"].items():
    delta = {}
    for m in legs["A1"]:
        a1, b, a2 = legs["A1"][m], legs["B1"][m], legs["A2"][m]
        am = (a1 + a2) / 2
        delta[m] = {"B_vs_meanA_pct": round(100 * (b / am - 1), 2), "B_vs_bestA_pct": round(100 * (b / max(a1, a2) - 1), 2),
                    "A_spread_pct": round(100 * abs(a1 - a2) / am, 2),
                    "bracketed": (b > max(a1, a2)) or (b < min(a1, a2))}
    legs["delta"] = delta
json.dump(out, open(sys.argv[2], "w"), indent=2)
print(f"{'c':>3} {'metric':<22} {'A1':>9} {'B':>9} {'A2':>9} {'B/meanA':>8} {'B/bestA':>8} {'Aspr':>6} br")
for c in map(str, CONCS):
    L = out["cells"][c]
    for m in ["http_stream_x_c", "http_e2e", "srv_decode_agg", "srv_acc_pct", "srv_dl", "srv_ms_per_win"]:
        dd = L["delta"][m]
        print(f"{c:>3} {m:<22} {L['A1'][m]:>9.2f} {L['B1'][m]:>9.2f} {L['A2'][m]:>9.2f} {dd['B_vs_meanA_pct']:>+8.2f} {dd['B_vs_bestA_pct']:>+8.2f} {dd['A_spread_pct']:>6.2f} {'Y' if dd['bracketed'] else '-'}")
for leg, v in out["legs"].items():
    print(leg, v["board"], "full_10240", v["residency"]["full_10240"], "valid", v["all_valid"], "drift", v["max_drift_pct"], "rcptVRAM", v["receipt_peak_vram_mib"])
