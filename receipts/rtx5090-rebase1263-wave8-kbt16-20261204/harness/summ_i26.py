"""Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai). Internal run perf summary (speed_receipt.py receipts)."""
import json, glob, os, statistics as s
os.chdir(os.path.expanduser("<work>/qwen4-work/lane3-dflash2"))
rows = {}
for d in sorted(glob.glob("speed/i26-*/receipt.json"), key=os.path.getmtime):
    r = json.load(open(d)); a = d.split("/")[1][4:]; o = {}
    for c in (1, 4, 8):
        cs = [x for x in r["cells"] if x["concurrency"] == c]
        if not cs: continue
        dk = "median_stream_tok_s" if c == 1 else "median_agg_decode_tok_s"
        o[f"c{c}_decode"] = round(s.mean(x[dk] for x in cs), 2); o[f"c{c}_decode_cells"] = [x[dk] for x in cs]
        o[f"c{c}_e2e"] = round(s.mean(x["median_agg_tok_s"] for x in cs), 2); o[f"c{c}_e2e_cells"] = [x["median_agg_tok_s"] for x in cs]
        o[f"c{c}_stream"] = round(s.mean(x["median_stream_tok_s"] for x in cs), 2)
        o[f"c{c}_ttft_s"] = round(s.mean(x["median_ttft_s"] for x in cs), 3)
    o["workloads"] = [x["workload"] for x in r["cells"] if x["concurrency"] == 1]
    o["prompt_tokens"] = sorted({x["median_prompt_tokens"] for x in r["cells"]}); o["all_valid"] = all(x["valid"] for x in r["cells"])
    o["peak_vram_mib"] = r["peak_vram_mib"]; o["timestamp"] = r["timestamp"]; o["drafter"] = r["drafter"]; o["engine"] = r["engine"]; rows[a] = o
    print(f"{a:22s} " + " ".join(f"c{c} dec {o[f'c{c}_decode']:7.2f} e2e {o[f'c{c}_e2e']:7.2f}" for c in (1, 4, 8) if f"c{c}_decode" in o) + f" vram {o['peak_vram_mib']} valid {o['all_valid']}")
json.dump(rows, open(os.path.expanduser("<work>/qwen4-work/screen/perf_summary.json"), "w"), indent=1)
