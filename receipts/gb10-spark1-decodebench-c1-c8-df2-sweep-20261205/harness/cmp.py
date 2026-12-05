"""cmp.py REF.ids.json CAND.ids.json -> per-c first differing token per slot; exit 1 on any mismatch."""
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
def fd(r, c):
    for i in range(min(len(r), len(c))):
        if r[i] != c[i]: return i
    return None if len(r) == len(c) else min(len(r), len(c))
res = {"ref": a["label"], "cand": b["label"], "by_c": {}}
ok = not a.get("error") and not b.get("error") and set(a["by_c"]) == set(b["by_c"])
for c, x in a["by_c"].items():
    y = b["by_c"].get(c)
    if y is None: ok = False; continue
    diffs = {i: fd(r, s) for i, (r, s) in enumerate(zip(x["ids"], y["ids"])) if fd(r, s) is not None}
    res["by_c"][c] = {"slots": len(x["ids"]), "tokens_compared": sum(len(r) for r in x["ids"]), "mismatched_slots": len(diffs), "first_diff": diffs}
    ok &= not diffs
res["exact"] = ok
print(json.dumps(res))
sys.exit(0 if ok else 1)
