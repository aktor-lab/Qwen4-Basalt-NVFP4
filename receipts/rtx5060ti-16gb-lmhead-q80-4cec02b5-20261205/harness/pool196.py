"""Internal run pooled two-order A/B/A + B/A/B (3 base + 3 cand launches per c). Lasse (Maxrio9) & Niklas Lenz (Nipale-ai)."""
import json, statistics as st
a = json.load(open("logs/aba196-analysis.json")); b = json.load(open("logs/bab196-analysis.json"))
K = ("warm_agg_decode", "warm_stream_decode", "warm_e2e", "warm_tail_s", "h0_agg_decode", "h0_e2e", "h0_tail_s", "startup_s")
out = {}
for c in ("c1", "c4", "c8"):
    L = a[c]["launches"] + (b[c]["launches"] if c in b else [])
    r = {"n_base": sum(x["arm"] == "base" for x in L), "n_cand": sum(x["arm"] == "cand" for x in L)}
    for k in K:
        bv = [x[k] for x in L if x["arm"] == "base"]; cv = [x[k] for x in L if x["arm"] == "cand"]
        r[k] = dict(base=[round(v, 2) for v in bv], cand=[round(v, 2) for v in cv], base_mean=round(st.mean(bv), 3),
                    cand_mean=round(st.mean(cv), 3), delta_pct=round(100 * (st.mean(cv) - st.mean(bv)) / st.mean(bv), 2),
                    base_median=round(st.median(bv), 3), cand_median=round(st.median(cv), 3))
    r["stalls_base"] = [x["stalls_ge_500ms"] for x in L if x["arm"] == "base"]
    r["stalls_cand"] = [x["stalls_ge_500ms"] for x in L if x["arm"] == "cand"]
    r["min_free_mib_base"] = min(x["min_free_mib"] for x in L if x["arm"] == "base")
    r["min_free_mib_cand"] = min(x["min_free_mib"] for x in L if x["arm"] == "cand")
    r["accept_pct"] = sorted({round(x["accept_pct"], 2) for x in L})
    r["batch_rows"] = sorted({w for x in L for w in x["batch_rows"]})
    r["dm_device_all"] = all(x["dm_device"] for x in L)
    r["ids_equal_all"] = all(o.get("ids_equal_B_vs_A1") and o.get("ids_equal_B_vs_A2") for o in (a[c], b.get(c, a[c])))
    r["fallbacks"] = sorted({f for x in L for f in x["fallbacks"]})
    out[c] = r
json.dump(out, open("logs/pooled196.json", "w"), indent=2)
for c, r in out.items():
    print(c, r["n_base"], r["n_cand"], " ".join(f"{k}={r[k]['base_mean']}->{r[k]['cand_mean']}({r[k]['delta_pct']:+.2f}%)" for k in ("warm_agg_decode","warm_e2e","h0_agg_decode","h0_e2e")), "stalls", r["stalls_base"], r["stalls_cand"], "minfree", r["min_free_mib_base"], r["min_free_mib_cand"], "acc", r["accept_pct"], "rows", r["batch_rows"], "ids", r["ids_equal_all"], "dm", r["dm_device_all"], "fb", r["fallbacks"])
