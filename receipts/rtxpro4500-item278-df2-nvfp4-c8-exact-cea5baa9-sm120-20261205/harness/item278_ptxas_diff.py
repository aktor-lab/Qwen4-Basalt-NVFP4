#!/usr/bin/env python3
"""Item #278 Tier-0 kernel-by-kernel ptxas diff: candidate cea5baa9 vs parent 6278d542 (forked from Item #258) (sm_120a, same toolchain).
Per kernel (anonymous-namespace hash normalised): registers, static SMEM, stack frame, spill stores/loads.
Flags any new or increased spill/stack record and any SMEM > 101376 B.
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai)."""
import json, re, sys
from collections import defaultdict
RE_ENTRY = re.compile(r"Compiling entry function '([^']+)' for '(sm_\w+)'")
RE_PROPS = re.compile(r"Function properties for (\S+)")
RE_STACK = re.compile(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads")
RE_USED = re.compile(r"Used (\d+) registers(?:.*?, (\d+) bytes smem)?")
RE_ANON = re.compile(r"_GLOBAL__N__[0-9a-f]{8}_(\d+_\w+?_cu)_[0-9a-f]{8}")

def norm(n): return RE_ANON.sub(r"_GLOBAL__N__\1", n)

def parse(path):
    recs = defaultdict(list); cur = None
    for line in open(path, errors="replace"):
        if (m := RE_ENTRY.search(line)):
            cur = {"name": norm(m.group(1)), "regs": 0, "smem": 0, "stack": 0, "spill_st": 0, "spill_ld": 0}
            recs[cur["name"]].append(cur); continue
        if cur is None: continue
        if (m := RE_STACK.search(line)):
            cur["stack"], cur["spill_st"], cur["spill_ld"] = map(int, m.groups())
        elif (m := RE_USED.search(line)):
            cur["regs"] = int(m.group(1)); cur["smem"] = int(m.group(2) or 0)
    return recs

def worst(rs):
    return {k: max(r[k] for r in rs) for k in ("regs", "smem", "stack", "spill_st", "spill_ld")} | {"instances": len(rs)}

p, c = parse(sys.argv[1]), parse(sys.argv[2])
P = {k: worst(v) for k, v in p.items()}; C = {k: worst(v) for k, v in c.items()}
tot = lambda D, k: sum(v[k] for v in D.values())
inc, changed = [], []
for k in sorted(set(P) & set(C)):
    a, b = P[k], C[k]
    if any(b[f] > a[f] for f in ("stack", "spill_st", "spill_ld")):
        inc.append({"kernel": k, "parent": a, "cand": b})
    if a != b:
        changed.append({"kernel": k, "parent": a, "cand": b})
added = sorted(set(C) - set(P)); removed = sorted(set(P) - set(C))
new_spill_added = [k for k in added if C[k]["spill_st"] or C[k]["spill_ld"] or C[k]["stack"]]
out = {"schema": "item278-ptxas-kernel-diff/1",
       "parent": {"kernels": len(P), "max_smem": max(v["smem"] for v in P.values()), "stack": tot(P, "stack"),
                  "spill_st": tot(P, "spill_st"), "spill_ld": tot(P, "spill_ld")},
       "cand": {"kernels": len(C), "max_smem": max(v["smem"] for v in C.values()), "stack": tot(C, "stack"),
                "spill_st": tot(C, "spill_st"), "spill_ld": tot(C, "spill_ld")},
       "added": added, "removed": removed, "added_with_spill_or_stack": new_spill_added,
       "new_or_increased_spill_stack": inc, "changed_records": changed, "smem_limit": 101376}
out["passed"] = (not inc and not new_spill_added and out["cand"]["max_smem"] <= 101376)
json.dump(out, open(sys.argv[3], "w"), indent=2)
print(json.dumps({k: out[k] for k in ("parent", "cand", "passed")}), "added", len(added), "removed", len(removed),
      "changed", len(changed), "inc", len(inc))
for r in changed[:40]: print(" ", r["kernel"][:150], r["parent"], "->", r["cand"])
