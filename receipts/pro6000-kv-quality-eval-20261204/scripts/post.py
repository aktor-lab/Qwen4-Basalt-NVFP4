#!/usr/bin/env python3
"""Item #35 post-processing: fill needle prefill/decode from server logs, build kv_eval_summary.json."""
import json, re, pathlib, statistics
B = pathlib.Path("/scratch/work/item35-kv-quality")
s = json.loads((B / "serve_summary.json").read_text()); kl = json.loads((B / "kl/kl_summary.json").read_text())
cal = json.loads((B / "needle_calibration.json").read_text())
pat = re.compile(r"done  pp=(\d+)/\d+c ([\d.]+)s (\d+)t/s  tg=(\d+) ([\d.]+)t/s")
for arm, r in s.items():
    if "needle" not in r: continue
    lines = (B / "serve" / f"{arm}.server.log").read_text().splitlines()
    for ctx, n in r["needle"].items():
        m = [pat.search(l) for l in lines if f"pp={n['prompt_tokens']}/" in l]
        m = [x for x in m if x and int(x.group(4)) == n["completion_tokens"]]
        if m:
            n["prefill_tok_s"] = int(m[-1].group(3)); n["decode_tok_s"] = float(m[-1].group(5)); n["prefill_s"] = float(m[-1].group(2))
def mean2(a, b, path):
    def g(r):
        for k in path: r = r[k]
        return r
    return round((g(s[a]) + g(s[b])) / 2, 2)
out = {"kl": {m: {k: kl[m][k] for k in ("overall", "overall_short", "overall_8k", "prompts") if k in kl[m]} for m in kl},
       "needle_calibration": {k: {"prompt_tokens": v["prompt_tokens"], "n_sent": v["n_sent"], "seed": v["seed"]} for k, v in cal.items()},
       "arms": s}
br = {}
for kv, a, b in (("fp16", "A1_fp16", "A2_fp16"), ("int8", "B1_int8", "B2_int8")):
    if a in s and b in s and s[b].get("done"):
        br[kv] = {f"8k_c{c}": {m: mean2(a, b, ["speed8k", f"c{c}", m]) for m in ("e2e", "decode")} for c in (1, 4, 8)}
        br[kv]["64k_c1"] = {m: mean2(a, b, ["speed64k", "c1", m]) for m in ("e2e", "decode")}
out["bracketed_means"] = br
(B / "kv_eval_summary.json").write_text(json.dumps(out, indent=2))
for arm, r in s.items():
    nd = r.get("needle", {})
    print(arm, r["kv"], {k: (v["correct"], v["peak_vram_mib"], v.get("prefill_tok_s"), v.get("decode_tok_s")) for k, v in nd.items()},
          "8k", {c: (r["speed8k"][c]["e2e"], r["speed8k"][c]["decode"]) for c in r.get("speed8k", {}) if c.startswith("c")}, r.get("speed8k", {}).get("peak_vram_mib_nvsmi"),
          "64k", (r.get("speed64k", {}).get("c1", {}).get("e2e"), r.get("speed64k", {}).get("c1", {}).get("decode")), r.get("speed64k", {}).get("peak_vram_mib_nvsmi"))
print(json.dumps(br, indent=1))
