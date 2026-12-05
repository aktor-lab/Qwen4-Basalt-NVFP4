import json, statistics as st, sys
from pathlib import Path
R = Path.home()/"qwen4-work/item221-enntity-8ebdcf00/speed"
out = {"cells": {}, "dl": {}, "legs": {}}
for leg in sorted(p for p in R.iterdir() if p.is_dir()):
    rc = json.loads((leg/"receipt.json").read_text()); ld = json.loads((leg/"leg_done.json").read_text())
    panel, arm = leg.name.rsplit("-", 1)
    a = arm[0] + ("emb" if "Eemb" in panel else "")
    panel = panel.replace("-Eemb", "")
    out["legs"][leg.name] = {"peak_vram_mib": ld["board"].get("peak_vram_mib"), "power_w": ld["board"].get("active_median_power_w"), "full_resident": ld["residency"]["full_10240"]}
    for c in rc["cells"]:
        if not c["valid"]: print("INVALID", leg.name, c)
        k = (panel, a, c["workload"], c["concurrency"])
        out["cells"].setdefault(str(k), []).append((c["median_stream_tok_s"], c["median_agg_decode_tok_s"], c["median_agg_tok_s"]))
    dls = [r["dl"] for r in ld["telemetry_rows"] if r["dl"] is not None]
    accs = [r["acc_pct"] for r in ld["telemetry_rows"] if r["acc_pct"] is not None]
    if dls: out["dl"].setdefault(f"{panel}|{a}", []).extend(dls); out["dl"].setdefault(f"{panel}|{a}|acc", []).extend(accs)
summary = {}
for k, v in out["cells"].items():
    summary[k] = {"n_legs": len(v), "stream": round(st.mean(x[0] for x in v), 2), "agg_decode": round(st.mean(x[1] for x in v), 2), "agg_e2e": round(st.mean(x[2] for x in v), 2), "legs_stream": [x[0] for x in v]}
for k in sorted(summary): print(k, summary[k])
dl = {k: {"n": len(v), "mean": round(st.mean(v), 3), "median": round(st.median(v), 3)} for k, v in out["dl"].items()}
for k in sorted(dl): print(k, dl[k])
for k, v in out["legs"].items(): print(k, v)
# deltas vs P
print("\nDELTAS vs P (mean over legs)")
for k in sorted(summary):
    t = eval(k)
    if t[1] == "P": continue
    pk = str((t[0], "P", t[2], t[3]))
    p = summary[pk]
    print(k, "stream %+.2f%%" % (100*(summary[k]["stream"]/p["stream"]-1)), "agg_decode %+.2f%%" % (100*(summary[k]["agg_decode"]/p["agg_decode"]-1)), "e2e %+.2f%%" % (100*(summary[k]["agg_e2e"]/p["agg_e2e"]-1)))
json.dump({"summary": summary, "dl": dl, "legs": out["legs"]}, open(R/"summary_item221.json", "w"), indent=1)
