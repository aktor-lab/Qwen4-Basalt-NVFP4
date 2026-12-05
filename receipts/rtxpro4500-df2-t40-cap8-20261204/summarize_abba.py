#!/usr/bin/env python3
"""Internal run cold ABBA summary: per-cell agg tok/s, TTFT, server.log dl and windows/s (tg/dl), min free VRAM.
Usage: summarize_abba.py <abba_root> <out.json>
Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)."""
import csv, json, re, statistics as st, sys
from pathlib import Path
TOTAL_MIB = 32623
DONE = re.compile(r"\] s\d+ done\s+pp=(\d+)/\d+c .*?tg=(\d+) ([\d.]+)t/s(?:\s+acc=(\d+)%)?(?:\s+dl=([\d.]+))?")
CFG = {"ctx8k": dict(concs=[1, 4, 8], wls=["code", "prose", "structured", "conv"]),
       "ctx32k": dict(concs=[1], wls=["code", "prose", "structured"])}
REPS = 3

def server_cells(log, cfg):
    rows = []
    for line in log.read_text(errors="replace").splitlines():
        m = DONE.search(line)
        if m and int(m.group(2)) >= 100:
            rows.append(dict(pp=int(m.group(1)), tg=int(m.group(2)), tps=float(m.group(3)),
                             acc=int(m.group(4)) if m.group(4) else None, dl=float(m.group(5)) if m.group(5) else 1.0, drafted=bool(m.group(5))))  # no dl printed => no drafts => 1 token/window
    out, i = {}, 0
    for wl in cfg["wls"]:
        for c in cfg["concs"]:
            n = REPS * c
            chunk = rows[i:i + n]; i += n
            if len(chunk) != n:
                out[(wl, c)] = None; continue
            dl = st.mean(r["dl"] for r in chunk); tps = st.mean(r["tps"] for r in chunk)
            out[(wl, c)] = dict(dl=round(dl, 3), stream_tps=round(tps, 2), win_per_s_stream=round(st.mean(r["tps"] / r["dl"] for r in chunk), 2),
                                acc_pct=(round(st.mean(r["acc"] for r in chunk if r["acc"] is not None), 1) if any(r["acc"] is not None for r in chunk) else None),
                                drafted_frac=round(sum(r["drafted"] for r in chunk) / n, 2))
    return out, len(rows), i

def board_peak(p):
    v = []
    for r in csv.reader(p.open()):
        try: v.append(float(r[1]))
        except Exception: pass
    return max(v)

def mean(x): return round(st.mean(x), 3) if x else None

res = {}
root = Path(sys.argv[1])
for br in sorted(p for p in root.iterdir() if p.is_dir() and p.name in CFG):
    cfg = CFG[br.name]; legs = {}
    for leg in sorted(br.iterdir()):
        if not (leg / "receipt.json").exists(): continue
        rec = json.loads((leg / "receipt.json").read_text())
        sc, nrows, used = server_cells(leg / "server.log", cfg)
        peak = board_peak(leg / "board.csv")
        cells = {}
        for x in rec["cells"]:
            k = (x["workload"], x["concurrency"]); s = sc.get(k)
            cells[f'{x["workload"]}_c{x["concurrency"]}'] = dict(valid=x["valid"], agg_tok_s=x["median_agg_tok_s"], agg_decode_tok_s=x["median_agg_decode_tok_s"],
                stream_tok_s=x["median_stream_tok_s"], ttft_s=x["median_ttft_s"], prompt_tokens=x["median_prompt_tokens"],
                **({} if s is None else s), agg_win_per_s=(round(x["median_agg_decode_tok_s"] / s["dl"], 2) if s else None))
        legs[leg.name] = dict(cells=cells, peak_vram_mib=peak, min_free_vram_mib=round(TOTAL_MIB - peak), server_done_rows=nrows, mapped_rows=used)
    A = [k for k in legs if k.startswith("B")]; B = [k for k in legs if k.startswith("C")]
    cmp = {}
    keys = sorted({c for l in legs.values() for c in l["cells"]}, key=lambda s: (int(s.split("_c")[1]), s))
    metrics = ["agg_decode_tok_s", "agg_tok_s", "stream_tok_s", "ttft_s", "dl", "win_per_s_stream", "agg_win_per_s", "acc_pct"]
    for c in sorted({int(k.split("_c")[1]) for k in keys}):
        ck = [k for k in keys if k.endswith(f"_c{c}")]
        for scope, kk in [(f"c{c}_all", ck)] + [(k, [k]) for k in ck]:
            d = {}
            for m in metrics:
                a = [legs[l]["cells"][k].get(m) for l in A for k in kk]; b = [legs[l]["cells"][k].get(m) for l in B for k in kk]
                if None in a + b or not a or not b: continue
                ma, mb = mean(a), mean(b)
                d[m] = dict(A_t8=ma, B_t40cap8=mb, delta_pct=round(100 * (mb - ma) / ma, 2))
            if scope.endswith("_all"):
                # per-leg means for spread
                d["agg_decode_legs"] = {l: mean([legs[l]["cells"][k]["agg_decode_tok_s"] for k in kk]) for l in A + B}
            cmp[scope] = d
    res[br.name] = dict(legs=legs, compare=cmp, min_free_vram_mib={l: legs[l]["min_free_vram_mib"] for l in legs})
Path(sys.argv[2]).write_text(json.dumps(res, indent=1))
for br, r in res.items():
    for scope, d in r["compare"].items():
        if scope.endswith("_all"):
            print(br, scope, {m: (v["A_t8"], v["B_t40cap8"], v["delta_pct"]) for m, v in d.items() if isinstance(v, dict) and "A_t8" in v}, d.get("agg_decode_legs"))
    print(br, "min_free_vram_mib", r["min_free_vram_mib"])
