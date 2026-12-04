import json, pathlib, sys
d = pathlib.Path(sys.argv[1]); R = {}
for p in d.glob("*/report.json"): R[p.parent.name] = json.loads(p.read_text())
def fd(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y: return i
    return None if len(a) == len(b) else min(len(a), len(b))
def cmp(x, y):
    return [fd(a, b) for a, b in zip(R[x]["slots"]["4"]["together"], R[y]["slots"]["4"]["together"])]
out = {"tok_s_together": {k: round(v["slots"]["4"]["tok_s"], 1) for k, v in sorted(R.items())}}
for arm in ("spec0", "dflash2", "mtp"):
    if f"base_{arm}" in R and f"src_{arm}" in R:
        out[f"rc_vs_base_{arm}_c4_together_firstdiff"] = cmp(f"base_{arm}", f"src_{arm}")
        out[f"rc_vs_base_{arm}_ref_identical"] = R[f"base_{arm}"]["reference"] == R[f"src_{arm}"]["reference"]
    for side in ("base", "src"):
        if arm != "spec0" and f"{side}_{arm}" in R and f"{side}_spec0" in R:
            out[f"{side}_{arm}_vs_{side}_spec0_c4_firstdiff"] = cmp(f"{side}_spec0", f"{side}_{arm}")
print(json.dumps(out, indent=1))
