#!/usr/bin/env python3
"""Internal run ABBA summary: per drafter x concurrency, base (A1,A2) vs RC (B1,B2). Uses analyze.arm() + per-rep receipt data.
cold = rep 0 of each cell (first timed batch at that shape), warm = median of reps 1..2. Workload aggregate = median over code/prose/structured."""
import json, pathlib, re, statistics as st, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent)); import analyze
R = pathlib.Path(__file__).parent; med = st.median; CONCS = (1, 4, 8)
def kv(p):
    return {l.split()[0].rstrip(":"): int(l.split()[1]) for l in open(p)}
def arm(name):
    d = R / name; a = analyze.arm(d, list(CONCS), 3)
    r = json.load(open(d / "receipt.json"))
    mb, ma, vb, va = kv(d/"meminfo_before"), kv(d/"meminfo_after"), kv(d/"vmstat_before"), kv(d/"vmstat_after")
    a["swapfree_delta_kib"] = ma["SwapFree"] - mb["SwapFree"]; a["pswpout_delta"] = va["pswpout"] - vb["pswpout"]
    t0 = (d/"started_at").read_text()[5:19].replace("T", " "); t1 = (d/"finished_at").read_text()[5:19].replace("T", " ")
    eng = [l for l in open(d/"engine.log", errors="replace") if t0 <= l[:14] <= t1]
    fb = [l.strip()[:200] for l in eng if re.search(r"fallback|falls? back|\bOOM\b|out of memory|(?<!no )error", l, re.I)]
    a["fallback_count"] = len(fb); a["fallback_lines"] = fb[:10]
    a["ple_mapped"] = any("GB10 mapped PLE" in l for l in eng)
    a["sha256"] = (d/"engine.sha256").read_text().split()[0]
    for c in CONCS:
        cells = [x for x in r["cells"] if x["concurrency"] == c]
        e = a["by"][f"8192/c{c}"]
        e["cold_agg"] = round(med(x["rep_agg_tok_s"][0] for x in cells), 2)
        e["warm_agg"] = round(med(med(x["rep_agg_tok_s"][1:]) for x in cells), 2)
        e["cold_agg_decode"] = round(med(x["rep_agg_decode_tok_s"][0] for x in cells), 2)
        e["warm_agg_decode"] = round(med(med(x["rep_agg_decode_tok_s"][1:]) for x in cells), 2)
        e.pop("per_wl", None)
    return a
names = sorted(p.parent.name for p in R.glob("*_*_*/receipt.json"))
arms = {n: arm(n) for n in names}
summ = {}
for dr in ("DF", "MTP"):
    A = [arms[n] for n in names if n.startswith(dr + "_A")]; B = [arms[n] for n in names if n.startswith(dr + "_B")]
    if len(A) < 2 or len(B) < 2: continue
    for c in CONCS:
        k = f"8192/c{c}"; row = {}
        for m in ("agg", "agg_decode", "cold_agg", "warm_agg", "cold_agg_decode", "warm_agg_decode", "stream", "ttft",
                  "srv_tps", "step_rate", "dl", "acc_pct", "eng_window_ms", "eng_step_rate", "eng_dl", "eng_rows", "eng_agg_tok_s", "eng_acc_pct"):
            va = [x["by"][k].get(m) for x in A]; vb = [x["by"][k].get(m) for x in B]
            if None in va or None in vb: continue
            ma, mb = st.mean(va), st.mean(vb)
            row[m] = {"base": round(ma, 2), "rc": round(mb, 2), "delta_pct": round(100*(mb/ma-1), 2) if ma else None,
                      "base_A1_A2": va, "rc_B1_B2": vb}
        summ[f"{dr}/c{c}"] = row
out = {"arms": arms, "summary": summ}
(R / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
for k, row in summ.items():
    print(k, {m: (v["base"], v["rc"], v["delta_pct"]) for m, v in row.items() if m in ("agg", "warm_agg", "cold_agg", "agg_decode", "eng_window_ms", "eng_step_rate", "step_rate", "acc_pct", "eng_acc_pct", "dl", "eng_dl")})
for n, a in arms.items():
    print(n, a["rc"], a["sha256"][:8], "peakRSS", a["peak_rss_gib"], "minAvail", a["min_avail_gib"], "swapFreeΔ", a["swapfree_delta_kib"],
          "pswpoutΔ", a["pswpout_delta"], "ple", a["ple_mapped"], "valid", a["all_valid"], a["timed_requests"], "/", a["expected_requests"], "fallbacks", a["fallback_count"])
