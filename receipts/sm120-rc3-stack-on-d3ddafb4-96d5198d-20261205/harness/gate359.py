#!/usr/bin/env python3
"""Internal run gate helpers (Lasse/Maxrio9 & Niklas Lenz/Nipale-ai).
  gate359.py pass   -> parity/gate_pass.json from fast_gate Tier 1 + parity-summary (G1 exact vs C, G2 self vs --spec 0)
  gate359.py perf   -> speed/perf_for_gate.json from the DF2 panel: mean of prose/code/conv, c1 stream and c8 E2E (A=d3ddafb4, B=head)"""
import json, statistics, sys
from cfg359 import ROOT
P, S = ROOT / "parity", ROOT / "speed"
if sys.argv[1] == "pass":
    t1 = json.loads((P / "gate_tier1.json").read_text())["status"]
    s = json.loads((P / "parity-summary.json").read_text())
    st = "PASS" if t1 == "PASS" and s["passed"] else "FAIL"
    (P / "gate_pass.json").write_text(json.dumps({"status": st, "tier1": t1, "G1_exact_H_vs_C": s["G1_pass"],
                                                  "G2_self_vs_spec0": s["G2_pass"], "problems": s["problems"]}, indent=1) + "\n")
    print("GATE", st, "tier1", t1, "G1", s["G1_pass"], "G2", s["G2_pass"], "problems", s["problems"])
else:
    panel = sys.argv[2] if len(sys.argv) > 2 else "df2"   # df2 = first run, df2r = the reversed-order retry (PRO 6000)
    c = json.loads((S / "analysis.json").read_text())[panel]["cells"]
    m = lambda cc, k, side: round(statistics.mean(c[f"{w}|c{cc}"][k][side] for w in ("prose", "code", "conv")), 2)
    perf = {"8k_c1_tok_s": m(1, "stream", "B"), "8k_c8_tok_s": m(8, "e2e", "B"),
            "base_8k_c1_tok_s": m(1, "stream", "A"), "base_8k_c8_tok_s": m(8, "e2e", "A"),
            "source": f"DF2 panel {panel}, mean of prose/code/conv; c1 median stream, c8 median E2E aggregate; A=d3ddafb4 B=96d5198d"}
    (S / ("perf_for_gate.json" if panel == "df2" else f"perf_for_gate-{panel}.json")).write_text(json.dumps(perf, indent=2) + "\n")
    print(json.dumps(perf))
