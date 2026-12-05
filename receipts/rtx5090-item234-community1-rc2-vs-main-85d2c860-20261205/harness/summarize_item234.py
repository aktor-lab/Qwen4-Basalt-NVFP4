"""Item #234 summary. Lasse (Maxrio9) and Niklas Lenz (Nipale-ai), equal collaborators."""
import csv, glob, json, statistics, sys
from pathlib import Path
out = Path(sys.argv[1]); rows = []
def nv(d):
    p = out / d / "nvsmi.csv"; pw, sm, mem, lim = [], [], [], set()
    if p.exists():
        for r in csv.reader(p.open()):
            try:
                if float(r[1]) > 100: pw.append(float(r[1])); sm.append(float(r[3])); mem.append(float(r[4]))
                lim.add(r[2].strip())
            except Exception: pass
    return dict(power_limit_w=",".join(sorted(lim)), busy_power_mean_w=round(statistics.mean(pw),1) if pw else None,
                busy_power_max_w=max(pw) if pw else None, busy_sm_mhz_median=statistics.median(sm) if sm else None,
                busy_sm_mhz_max=max(sm) if sm else None, busy_mem_mhz_median=statistics.median(mem) if mem else None)
for d in sorted(p.name for p in out.iterdir() if p.is_dir() and p.name != "parity"):
    r = {"leg": d}
    cj = glob.glob(str(out / d / "community/runs/*/*.json"))
    if cj:
        c = json.load(open(cj[0])); r["mode"] = "community-1"
        for k in ("commit","decode_tps","decode_conv_tps","decode_struct_tps","decode_prose_tps","accept_conv_pct","accept_struct_pct","accept_prose_pct","draft_len_conv","draft_len_struct","draft_len_prose","prefill_16k_tps","prefill_64k_tps","engine_args"):
            r[k] = c.get(k)
    elif (out / d / "bench.json").exists():
        b = json.load(open(out / d / "bench.json")); R = b["results"]; r["mode"] = "decode-only"
        tok = sum(x["tokens"] for x in R); s = sum(x["tokens"] / x["tok_s"] for x in R)
        r["decode_tps"] = round(tok / s, 1)
        for n, x in zip(("conv","struct","prose"), R):
            r[f"decode_{n}_tps"] = round(x["tok_s"], 1); r[f"accept_{n}_pct"] = round(x["acceptance_pct"], 1)
            r[f"draft_len_{n}"] = round(x["mean_draft_len"], 2); r[f"tokens_per_window_{n}"] = round(x["tokens_per_window"], 2)
            r[f"ms_per_window_{n}"] = round(x["ms_per_window"], 3)
    r.update(nv(d)); rows.append(r)
json.dump(rows, open(out / "summary_item234.json", "w"), indent=1)
keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "leg", k))
with open(out / "summary_item234.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
for r in rows:
    print(r["leg"], r.get("mode"), r.get("decode_tps"), r.get("decode_conv_tps"), r.get("decode_struct_tps"), r.get("decode_prose_tps"),
          "acc", r.get("accept_conv_pct"), r.get("accept_struct_pct"), r.get("accept_prose_pct"),
          "dl", r.get("draft_len_conv"), r.get("draft_len_struct"), r.get("draft_len_prose"),
          "pp", r.get("prefill_16k_tps"), r.get("prefill_64k_tps"),
          "pw", r["power_limit_w"], r["busy_power_mean_w"], r["busy_power_max_w"], "sm", r["busy_sm_mhz_median"], r["busy_sm_mhz_max"], "mem", r["busy_mem_mhz_median"])
