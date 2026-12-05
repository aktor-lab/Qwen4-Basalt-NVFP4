#!/usr/bin/env python3
"""Map internal run ABBA into fast_gate Tier-2 perf slots for one lever and one mode (slot names are fixed by fast_gate):
  8k_c1_tok_s <- c=1 per-stream decode tok/s, worst-ratio workload of {prose, conv}
  8k_c8_tok_s <- c=8 E2E agg tok/s, worst-ratio workload of {prose, conv}
base_* = the A-arm mean of the same cell. Lasse (Maxrio9) & Niklas Lenz (Nipale-ai)."""
import json, sys
an = json.load(open(sys.argv[1])); arm = sys.argv[2]; panel = sys.argv[3]
cells = an["panels"][panel]["cells"]
out = {"arm": arm, "panel": panel, "slot_mapping": {}}
for slot, c, m in (("8k_c1_tok_s", 1, "median_stream_tok_s"), ("8k_c8_tok_s", 8, "median_agg_tok_s")):
    best = None
    for wl in ("prose", "conv"):
        e = cells[f"{wl}|c{c}"][m]
        r = e["arms"][arm]["mean"] / e["A_mean"]
        if best is None or r < best[0]:
            best = (r, wl, e)
    out[slot] = best[2]["arms"][arm]["mean"]
    out["base_" + slot] = best[2]["A_mean"]
    out["slot_mapping"][slot] = f"{panel} c={c} {best[1]} {m} (worst of prose/conv)"
print(json.dumps(out))
