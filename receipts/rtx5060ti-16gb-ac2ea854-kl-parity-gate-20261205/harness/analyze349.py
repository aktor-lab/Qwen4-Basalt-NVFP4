"""Internal run (a): compare.py (Showdown #1, unchanged) on the two RTX 5060 Ti box profile scores + the pass rule.
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai)."""
import json, subprocess, sys
from pathlib import Path
R = Path("<work>/qwen4-bench/run")
WL = ["prose", "code", "conv", "structured"]
subprocess.run([str(R / "venv/bin/python"), "-I", str(R / "compare.py"), "--packs", f"P2a49=q/P2a49,Pac2e=q/Pac2e", "--ref", "P2a49",
                "--out", "q/compare349.json"], cwd=R, check=True)
c = json.loads((R / "q/compare349.json").read_text())
A, B, D = c["packs"]["P2a49"], c["packs"]["Pac2e"], c["paired"]["Pac2e_minus_P2a49"]
Internal run = {"prose": 0.1594, "code": 0.0196, "conv": 0.1195, "structured": 0.0221, "pooled": 0.0879}
tab = []
for w in WL + ["pooled"]:
    tab.append({"scope": w, "rows": A[w]["rows"],
                "2a49b086": {"kld": A[w]["kld_mean"], "kld_ci95": [A[w]["kld_mean"] - 1.96 * A[w]["kld_se"], A[w]["kld_mean"] + 1.96 * A[w]["kld_se"]], "top1": A[w]["top1"], "ppl_ratio": A[w]["ppl_ratio"]},
                "ac2ea854": {"kld": B[w]["kld_mean"], "kld_ci95": [B[w]["kld_mean"] - 1.96 * B[w]["kld_se"], B[w]["kld_mean"] + 1.96 * B[w]["kld_se"]], "top1": B[w]["top1"], "ppl_ratio": B[w]["ppl_ratio"]},
                "delta": {"d_kld": D[w]["d_kld"], "d_kld_ci95": D[w]["d_kld_ci95"], "d_kld_rel_pct": D[w]["d_kld_rel_pct"], "d_top1_pp": 100 * D[w]["d_top1"],
                          "d_top1_ci95_pp": [100 * x for x in D[w]["d_top1_ci95"]]},
                "N85_kld": Internal run[w], "repro_rel_pct_vs": 100 * (A[w]["kld_mean"] / internal run[w] - 1)})
p = D["pooled"]
rule = {
    "no_worse_pooled": p["d_kld"] <= 0 or p["d_kld_ci95"][0] <= 0,
    "no_worse_pooled_point": p["d_kld"] <= 0,
    "prose_regression_ci_excl_0": D["prose"]["d_kld_ci95"][0] > 0,
    "conv_regression_ci_excl_0": D["conv"]["d_kld_ci95"][0] > 0,
    "tier1_kld_increment_le_0.030": p["d_kld"] <= 0.030,
    "tier1_ppl_ratio_le_1.05": B["pooled"]["ppl_ratio"] <= 1.05,
}
out = {"table": tab, "rule": rule}
(R / "q/analysis349.json").write_text(json.dumps(out, indent=1) + "\n")
for t in tab:
    a, b, d = t["2a49b086"], t["ac2ea854"], t["delta"]
    print(f"{t['scope']:<10} 2a49 {a['kld']:.4f} [{a['kld_ci95'][0]:.4f},{a['kld_ci95'][1]:.4f}] {100*a['top1']:.2f}% {a['ppl_ratio']:.4f} | "
          f"ac2e {b['kld']:.4f} [{b['kld_ci95'][0]:.4f},{b['kld_ci95'][1]:.4f}] {100*b['top1']:.2f}% {b['ppl_ratio']:.4f} | "
          f"d {d['d_kld']:+.4f} [{d['d_kld_ci95'][0]:+.4f},{d['d_kld_ci95'][1]:+.4f}] ({d['d_kld_rel_pct']:+.1f}%) dtop1 {d['d_top1_pp']:+.2f}pp | 335 {t['N85_kld']} ({t['repro_rel_pct_vs']:+.1f}%)")
print(json.dumps(rule))
