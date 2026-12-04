"""Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
Item #26: per-cell token-ID parity of every trial dir vs the cached af7153c7 spec-0 oracle; exit 1 if any tag fails."""
import json, sys
from pathlib import Path
H = Path.home() / "qwen4-work/item26-screen"; O = Path.home() / "qwen4-work/item4-screen/trials"
N = ("conv", "struct", "prose", "code"); out = {}; bad = 0
tags = sorted({d.name.rsplit("-", 1)[0] for d in (H / "trials").iterdir() if (d / "rows.json").exists() and d.name.rsplit("-", 1)[1] in ("short", "batch")})
for tag in tags:
    m = t = 0; cells = {}; rates = {}
    for kind in ("short", "batch"):
        d = H / "trials" / f"{tag}-{kind}"
        if not (d / "rows.json").exists(): cells[f"{kind}"] = "missing"; continue
        c = json.loads((d / "rows.json").read_text()); r = json.loads((O / f"base-af7153c7-direct-int8-0-{kind}" / "rows.json").read_text())
        for n in N:
            a, b = c[n]["ids"], r[n]["ids"]
            f = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
            if f is None and len(a) != len(b): f = min(len(a), len(b))
            cells[f"{kind}/{n}"] = "match" if f is None else f"first_diff@{f}"; m += (128 if f is None else f); t += 128
            if "rate" in c[n]: rates[f"{kind}/{n}"] = round(c[n]["rate"], 1)
    ok = t == 1024 and all(v == "match" for v in cells.values()); bad += not ok
    out[tag] = dict(prefix_matched=m, total=t, passed=ok, cells=cells, solo_128tok_rate=rates)
    print(f"{tag:58s} {m}/{t} " + ("PASS" if ok else "FAIL " + str({k: v for k, v in cells.items() if v != "match"})))
json.dump(out, open(H / "gates/parity_vs_af7153c7.json", "w"), indent=1)
sys.exit(1 if bad or not tags else 0)
