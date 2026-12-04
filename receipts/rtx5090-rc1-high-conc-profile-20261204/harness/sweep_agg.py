#!/usr/bin/env python3
"""Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
Item #98 sweep aggregation: client receipts + engine per-256-window telemetry (steady blocks with slots>=0.9c) + board VRAM."""
import json, re, statistics as st, sys
from datetime import datetime, timedelta
from pathlib import Path
H = Path("/home/lasse/qwen4-work/item98-profile/speed")
TZ = timedelta(hours=1)  # system-a local CET
W1 = re.compile(r"^(\d\d-\d\d \d\d:\d\d:\d\d) basalt batch: (\d+) windows, ([\d.]+) rows each: window ([\d.]+) ms \(commit ([\d.]+), draft ([\d.]+)\), between windows ([\d.]+) ms")
W2 = re.compile(r"per window: ([\d.]+) slots, ([\d.]+) tokens kept, ([\d.]+) drafts offered, ([\d.]+) accepted")
W3 = re.compile(r"per window: GPU-reach wait ([\d.]+) ms, host per layer ([\d.]+) ms .*?; per layer: ([\d.]+) CPU experts \(([\d.]+) entries\), ([\d.]+) VRAM hits, ([\d.]+) over PCIe")
SOLO = re.compile(r"^(\d\d-\d\d \d\d:\d\d:\d\d) basalt serve: prompt (\d+) tokens.*?, (\d+) generated in (\d+) ms \(([\d.]+) tok/s\), drafts accepted (\d+) of (\d+)")
EC = re.compile(r"^(\d\d-\d\d \d\d:\d\d:\d\d) basalt serve: elastic KV: .*the expert cache (\d+) -> (\d+) slots")
def ts_eng(s): return datetime.strptime("2026-" + s, "%Y-%m-%d %H:%M:%S") - TZ
def ts_utc(s): return datetime.strptime(s[:19], "%Y-%m-%dT%H:%M:%S")
def ts_board(s): return datetime.strptime(s.strip()[:19], "%Y/%m/%d %H:%M:%S") - TZ
def m(x): x = [v for v in x if v is not None]; return round(st.mean(x), 3) if x else None
res = {}
for leg in sorted(p for p in H.iterdir() if (p / "cells.txt").exists()):
    cells = {}
    for l in (leg / "cells.txt").read_text().splitlines():
        k, c = l.split()[0], int(l.split()[1][2:]); t = ts_utc(l.split()[-1])
        cells.setdefault(c, {})[k] = t
    elog = (leg / "engine.log").read_text(errors="replace").splitlines() if (leg / "engine.log").exists() else []
    blocks = []; ec = []; solo = []
    for i, l in enumerate(elog):
        a = W1.match(l)
        if a:
            b = {"t": ts_eng(a[1]), "rows": float(a[3]), "win_ms": float(a[4]), "commit_ms": float(a[5]), "draft_ms": float(a[6]), "between_ms": float(a[7])}
            for l2 in elog[i+1:i+4]:
                x = W2.search(l2)
                if x: b.update(slots=float(x[1]), kept=float(x[2]), offered=float(x[3]), accepted=float(x[4]))
                y = W3.search(l2)
                if y: b.update(host_layer_ms=float(y[2]), cpu_experts=float(y[3]), vram_hits=float(y[5]), pcie=float(y[6]))
            blocks.append(b)
        so = SOLO.match(l)
        if so and int(so[3]) >= 500: solo.append((ts_eng(so[1]), int(so[3]), int(so[4]), float(so[5]), int(so[6]), int(so[7])))
        e = EC.match(l)
        if e: ec.append((ts_eng(e[1]), int(e[3])))
    board = []
    for l in (leg / "board.csv").read_text().splitlines():
        p = l.split(",")
        if len(p) >= 7:
            try: board.append((ts_board(p[0]), int(p[1]), float(p[5]), p[6].strip()))
            except Exception: pass
    out = {}
    for c, t in sorted(cells.items()):
        if "CELL_END" not in t: continue
        a, z = t["CELL_START"], t["CELL_END"]
        rec = json.loads((leg / f"receipt_c{c}.json").read_text())["cells"]
        r = {"client_agg_e2e_tok_s": m([x["median_agg_tok_s"] for x in rec]), "client_stream_tok_s": m([x["median_stream_tok_s"] for x in rec]),
             "client_agg_decode_tok_s": m([x["median_agg_decode_tok_s"] for x in rec]), "ttft_s": m([x["median_ttft_s"] for x in rec]),
             "prompt_tokens": [x["median_prompt_tokens"] for x in rec], "valid": all(x["valid"] for x in rec)}
        bb = [b for b in blocks if a <= b["t"] <= z + timedelta(seconds=2) and "slots" in b]
        sb = [b for b in bb if b["slots"] >= 0.9 * c] or ([max(bb, key=lambda b: b["slots"])] if bb else [])
        if sb:
            cyc = [b["win_ms"] + b["between_ms"] for b in sb]
            r.update(steady_blocks=len(sb), all_blocks=len(bb), slots=m([b["slots"] for b in sb]), eff_batch_rows=m([b["rows"] for b in sb]),
                     ms_per_window=m([b["win_ms"] for b in sb]), between_ms=m([b["between_ms"] for b in sb]), commit_ms=m([b["commit_ms"] for b in sb]), draft_ms=m([b["draft_ms"] for b in sb]),
                     cycle_ms=m(cyc), passes_s=m([1000 / x for x in cyc]),
                     kept_per_window=m([b["kept"] for b in sb]), dl=m([b["kept"] / b["slots"] for b in sb]),
                     acceptance_pct=m([100 * b["accepted"] / b["offered"] if b["offered"] else None for b in sb]),
                     drafts_offered=m([b["offered"] for b in sb]),
                     steady_agg_decode_tok_s=m([1000 * b["kept"] / (b["win_ms"] + b["between_ms"]) for b in sb]),
                     gpu_window_only_tok_s=m([1000 * b["kept"] / b["win_ms"] for b in sb]),
                     vram_hits_per_layer=m([b.get("vram_hits") for b in sb]), cpu_experts_per_layer=m([b.get("cpu_experts") for b in sb]), pcie_per_layer=m([b.get("pcie") for b in sb]),
                     host_per_layer_ms=m([b.get("host_layer_ms") for b in sb]))
            r["steady_per_user_tok_s"] = round(r["steady_agg_decode_tok_s"] / r["slots"], 2)
        if c == 1:
            ss = [x for x in solo if a <= x[0] <= z + timedelta(seconds=2)]
            if ss:
                r.update(solo_requests=len(ss), steady_per_user_tok_s=m([x[3] for x in ss]), steady_agg_decode_tok_s=m([x[3] for x in ss]), slots=1, eff_batch_rows=None,
                         acceptance_pct=m([100*x[4]/x[5] if x[5] else None for x in ss]), dl=(round(sum(x[1] for x in ss)/max(1, sum(x[1]-x[4] for x in ss)), 3) if any(x[5] for x in ss) else 1.0))
                r["passes_s"] = round(r["steady_per_user_tok_s"]/r["dl"], 2); r["ms_per_window"] = round(1000/r["passes_s"], 3)
        bv = [x for x in board if a <= x[0] <= z]
        if bv: r.update(peak_vram_mib=max(x[1] for x in bv), mean_power_w=round(st.mean(x[2] for x in bv), 1), power_limit=sorted({x[3] for x in bv}))
        ecs = [n for tt, n in ec if a <= tt <= z]
        r["min_expert_cache_slots"] = min(ecs) if ecs else None
        out[str(c)] = r
    res[leg.name] = out
json.dump(res, open(sys.argv[1] if len(sys.argv) > 1 else H.parent / "sweep_summary.json", "w"), indent=1)
for leg, o in res.items():
    for c, r in o.items():
        print(leg, c, {k: r.get(k) for k in ("client_agg_e2e_tok_s","steady_agg_decode_tok_s","steady_per_user_tok_s","ttft_s","eff_batch_rows","ms_per_window","between_ms","passes_s","dl","acceptance_pct","peak_vram_mib","min_expert_cache_slots","vram_hits_per_layer","cpu_experts_per_layer")})
