#!/usr/bin/env python3
"""Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
Item #77 ABBA aggregation -> speed/item77_summary.json"""
import json, re, statistics as st
from pathlib import Path
H = Path("/home/lasse/qwen4-work/item77-screen/speed")
raw = json.loads((H / "summary_raw.json").read_text())
DONE = re.compile(r"done\s+pp=(\d+)/0c\s+[\d.]+s\s+\d+t/s\s+tg=400\s+([\d.]+)t/s\s+acc=(\d+)%\s+dl=([\d.]+)")
def mean(x): return round(st.mean(x), 3)
def pct(b, c): return round((c / b - 1) * 100, 2)
S = {"prefill": {}, "decode": {}, "legs": {}}
for a, v in raw.items():
    S["legs"][a] = {"peak_vram_mib": v["peak_vram_mib"], "power_limit_w": v["power_limit_w"]}
# prefill
for ctx in (32768, 131072):
    per = {}
    for a in ("B1", "C1", "C2", "B2"):
        v = raw[f"pf-{a}"]; cells = [c for c in v["rows"] if c["ctx"] == ctx]
        per[a] = {"ttft_s": mean([c["median_ttft_s"] for c in cells]),
                  "wall_prompt_per_ttft_tok_s": mean([c["median_prefill_tok_s"] for c in cells]),
                  "engine_pp_tok_s": v[f"engine_pp_tok_s_{ctx}"],
                  "prompt_tokens": [c["median_prompt_tokens"] for c in cells]}
    agg = {}
    for k in ("ttft_s", "wall_prompt_per_ttft_tok_s", "engine_pp_tok_s"):
        b = mean([per["B1"][k], per["B2"][k]]); c = mean([per["C1"][k], per["C2"][k]])
        agg[k] = {"baseline": b, "candidate": c, "delta_pct": pct(b, c)}
    S["prefill"][str(ctx)] = {"legs": per, "agg": agg}
# decode
for conc in (1, 4, 8):
    per = {}
    for a in ("B1", "C1", "C2", "B2"):
        cells = [c for c in raw[f"dec-{a}"]["rows"] if c["concurrency"] == conc]
        per[a] = {k: mean([c[k] for c in cells]) for k in ("median_stream_tok_s", "median_agg_tok_s", "median_agg_decode_tok_s", "median_ttft_s")}
    agg = {}
    for k in per["B1"]:
        b = mean([per["B1"][k], per["B2"][k]]); c = mean([per["C1"][k], per["C2"][k]])
        agg[k] = {"baseline": b, "candidate": c, "delta_pct": pct(b, c)}
    S["decode"][str(conc)] = {"legs": per, "agg": agg}
# c=1 acceptance / passes from server log (solo tg=400 requests are the c=1 cells: first 3 workloads x reps)
acc = {}
for a in ("B1", "C1", "C2", "B2"):
    rows = [(float(t), int(ac), float(dl)) for p, t, ac, dl in DONE.findall((H / f"dec-{a}" / "server.log").read_text())]
    acc[a] = {"n_requests": len(rows), "acceptance_pct": mean([r[1] for r in rows]), "dl_tokens_per_window": mean([r[2] for r in rows])}
S["acceptance_all_requests"] = acc
for side, arms in (("baseline", ("B1", "B2")), ("candidate", ("C1", "C2"))):
    dec = mean([S["decode"]["1"]["legs"][x]["median_stream_tok_s"] for x in arms])
    dl = mean([acc[x]["dl_tokens_per_window"] for x in arms])
    S.setdefault("c1_passes", {})[side] = {"decode_tok_s": dec, "dl": dl, "passes_s": round(dec / dl, 2), "window_ms": round(1000 * dl / dec, 3)}
(H / "item77_summary.json").write_text(json.dumps(S, indent=1) + "\n")
for ctx, v in S["prefill"].items(): print("PF", ctx, json.dumps(v["agg"]))
for c, v in S["decode"].items(): print("DEC c=", c, json.dumps(v["agg"]))
print(json.dumps(S["acceptance_all_requests"])); print(json.dumps(S["c1_passes"]))
print(json.dumps(S["legs"]))
