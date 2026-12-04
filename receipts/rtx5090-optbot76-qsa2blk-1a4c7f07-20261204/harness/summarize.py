#!/usr/bin/env python3
"""Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
Item #77 summary of cold ABBA legs (receipt.json + server-log engine pp telemetry + board.csv)."""
import json, re, statistics as st, sys
from pathlib import Path
H = Path("/home/lasse/qwen4-work/item77-screen/speed")
PP = re.compile(r"done\s+pp=(\d+)/0c\s+([\d.]+)s\s+(\d+)t/s")
def leg(arm):
    d = H / arm
    r = json.loads((d / "receipt.json").read_text())
    rows = r["cells"]
    pp = [(int(a), float(b), int(c)) for a, b, c in PP.findall((d / "server.log").read_text())]
    board = [l.split(",") for l in (d / "board.csv").read_text().splitlines() if l.count(",") >= 7]
    vram = max(int(b[1]) for b in board); pl = sorted({b[6].strip() for b in board})
    return rows, pp, vram, pl
out = {}
for kind in ("pf", "dec"):
    for arm in ("B1", "C1", "C2", "B2"):
        a = f"{kind}-{arm}"
        if not (H / a / "receipt.json").exists(): continue
        rows, pp, vram, pl = leg(a)
        out[a] = {"rows": rows, "peak_vram_mib": vram, "power_limit_w": pl}
        if kind == "pf":
            for ctx in (32768, 131072):
                lo, hi = ctx * 0.97, ctx * 1.03
                sel = [p[2] for p in pp if lo <= p[0] <= hi]
                out[a][f"engine_pp_tok_s_{ctx}"] = round(st.median(sel), 1) if sel else None
                out[a][f"engine_pp_n_{ctx}"] = len(sel)
json.dump(out, sys.stdout, indent=1)
