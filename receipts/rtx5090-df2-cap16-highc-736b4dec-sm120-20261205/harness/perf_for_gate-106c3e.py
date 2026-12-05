#!/usr/bin/env python3
"""Map internal run high-c ABBA into fast_gate Tier-2 perf slots (slot names are fixed by fast_gate):
  8k_c1_tok_s slot <- DF2 c=16 E2E agg tok/s, min-ratio workload of {prose, conv}
  8k_c8_tok_s slot <- DF2 c=32 E2E agg tok/s, min-ratio workload of {prose, conv}
Champion thresholds (base_*) are the A-arm means of the same workload/cell. Lasse (Maxrio9) & Niklas Lenz (Nipale-ai)."""
import json, sys
an = json.load(open(sys.argv[1]))
cells = next(iter(an["panels"].values()))["cells"]
out = {"slot_mapping": {}}
for slot, c in (("8k_c1_tok_s", 16), ("8k_c8_tok_s", 32)):
    best = None
    for wl in ("prose", "conv"):
        m = cells[f"{wl}|c{c}"]["median_agg_tok_s"]
        r = m["B_mean"] / m["A_mean"]
        if best is None or r < best[0]:
            best = (r, wl, m)
    out[slot] = best[2]["B_mean"]
    out["base_" + slot] = best[2]["A_mean"]
    out["slot_mapping"][slot] = f"DF2 c={c} {best[1]} median_agg_tok_s (worst of prose/conv)"
print(json.dumps(out))
