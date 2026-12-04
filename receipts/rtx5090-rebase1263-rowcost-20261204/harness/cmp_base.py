"""Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
Token-ID parity of the #1263 rebase vs the same-toolchain #1263 baseline af7153c7 and vs the pinned 9e738488 oracle."""
import json, sys
from pathlib import Path
L = Path.home() / "qwen4-work/lane3-dflash2/trials"; N = ("conv", "struct", "prose", "code")
def load(p): return json.loads((Path(p) / "rows.json").read_text())
out = {}
def cmp(tag, ct, rt):
    m = t = 0; cells = {}
    for kind in ("short", "batch"):
        c = load(ct.format(kind=kind)); r = load(rt.format(kind=kind))
        for n in N:
            a, b = c[n]["ids"], r[n]["ids"]; assert len(a) == len(b) == 128
            f = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
            cells[f"{kind}/{n}"] = "match" if f is None else f"first_diff@{f}"; m += (128 if f is None else f); t += 128
    ok = all(v == "match" for v in cells.values())
    out[tag] = dict(prefix_matched=m, total=t, passed=ok, cells=cells)
    print(f"{tag:60s} {m}/{t} " + ("PASS" if ok else "FAIL " + str({k: v for k, v in cells.items() if v != "match"})))
T = "trials/{}-direct-int8-{}-{{kind}}"; O = str(L / "ref-direct-int8-0-{kind}")
for arg in sys.argv[1:]:
    tag, w = arg.split(":")
    cmp(f"{tag} w{w} vs base-af7153c7 spec0", T.format(tag, w), T.format("base-af7153c7", 0))
cmp("base-af7153c7 mtp spec8 vs base-af7153c7 spec0", T.format("base-af7153c7-mtp8", 0), T.format("base-af7153c7", 0))
cmp("base-af7153c7 spec0 vs 9e738488 oracle", T.format("base-af7153c7", 0), O)
cmp("r1263 spec0 vs 9e738488 oracle", T.format("r1263", 0), O)
json.dump(out, open("gates/r1263.parity_vs_base.json", "w"), indent=1)
