import json, statistics as st, pathlib
R = pathlib.Path.home() / "qwen4-work/item242/abba"
for leg in ("a1", "b1", "b2", "a2"):
    ls = json.load(open(R / f"df2_{leg}/leg_summary.json"))["telemetry"]["by_cell"]
    for x in json.load(open(R / f"df2_{leg}/receipt.json"))["cells"]:
        if x["concurrency"] == 1:
            b = ls[f"{x['workload']}_c1"]
            print("df2", leg, x["workload"], x["median_stream_tok_s"], "dl", b["mean_dl"], "acc", b["mean_acc_pct"], "ms/win", b["mean_ms_per_win"])
clk = {}
for d in sorted(R.iterdir()):
    rows = [l.split(",") for l in (d / "telemetry.csv").read_text().splitlines()[1:]]
    busy = [float(r[1]) for r in rows if len(r) > 2 and r[2].strip() not in ("", "[N/A]") and float(r[2]) > 15]
    allc = [float(r[1]) for r in rows if len(r) > 1 and r[1].strip().replace('.', '').isdigit()]
    clk[d.name] = {"samples": len(allc), "busy_samples": len(busy), "median_busy_sm_mhz": st.median(busy) if busy else None, "max_sm_mhz": max(allc) if allc else None}
    print(d.name, clk[d.name])
json.dump(clk, open(R.parent / "sysstate/clock_summary.json", "w"), indent=2)
