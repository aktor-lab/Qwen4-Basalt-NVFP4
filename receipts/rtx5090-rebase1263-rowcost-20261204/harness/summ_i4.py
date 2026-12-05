"""Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai). Internal run perf summary."""
import json, glob, os, statistics as s
os.chdir(os.path.expanduser("<work>/qwen4-work/lane3-dflash2"))
rows = {}
for d in sorted(glob.glob("speed/i4-*/receipt.json"), key=os.path.getmtime):
    r = json.load(open(d)); a = d.split("/")[1][3:]; o = {}
    for c in (1, 4, 8):
        cs = [x for x in r["cells"] if x["concurrency"] == c]
        if not cs: continue
        k = "median_stream_tok_s" if c == 1 else "median_agg_tok_s"
        o[f"c{c}"] = round(s.mean(x[k] for x in cs), 2); o[f"c{c}_cells"] = [x[k] for x in cs]
    o["workloads"] = sorted({x["workload"] for x in r["cells"]}, key=[x["workload"] for x in r["cells"]].index)
    o["peak_vram_mib"] = r["peak_vram_mib"]; o["timestamp"] = r["timestamp"]; o["drafter"] = r["drafter"]; o["engine"] = r["engine"]; rows[a] = o
    print(f"{a:30s} " + " ".join(f"c{c} {o[f'c{c}']:7.2f} {o[f'c{c}_cells']}" for c in (1, 4, 8) if f"c{c}" in o) + f" vram {o['peak_vram_mib']}")
json.dump(rows, open(os.path.expanduser("<work>/qwen4-work/screen/perf_summary.json"), "w"), indent=1)
