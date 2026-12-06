#!/usr/bin/env python3
"""Internal run Tier-0: per-kernel ptxas delta (spill stores/loads, stack, smem, regs), candidate vs parent log, sm_120a (pairs: H 96d5198d vs P d3ddafb4, B 250fdaa9 vs P, C d2d4f1ff vs P, H vs C),
via compile_stage.py check-ptxas JSON; anonymous-namespace hashes normalized. Lasse (Maxrio9) & Niklas Lenz (Nipale-ai)."""
import json, re, subprocess, sys
from pathlib import Path
cs, plog, clog, out = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4])
def gate(log):
    r = subprocess.run([sys.executable, cs, "check-ptxas", "--log", log], capture_output=True, text=True)
    return json.loads(r.stdout)
NORM = re.compile(r"_GLOBAL__N__[0-9a-f]+_\d+_(\w+?_cu)_[0-9a-f]+")
def per_kernel(g):
    d = {}
    for k in g.get("kernels", []):
        n = NORM.sub(r"_GLOBAL__N__\1", k["kernel"])
        cur = d.setdefault(n, {"registers": 0, "smem_bytes": 0, "stack_bytes": 0, "spill_stores": 0, "spill_loads": 0})
        for f in cur:
            cur[f] = max(cur[f], int(k.get(f) or 0))
    return d
gp, gc = gate(plog), gate(clog)
kp, kc = per_kernel(gp), per_kernel(gc)
new_spill, worse, changed = [], [], []
for n, c in kc.items():
    p = kp.get(n)
    if p is None:
        if c["spill_stores"] or c["spill_loads"] or c["stack_bytes"]:
            new_spill.append({"kernel": n, **c})
        continue
    if any(c[f] > p[f] for f in ("spill_stores", "spill_loads", "stack_bytes")):
        worse.append({"kernel": n, "parent": p, "candidate": c})
    if c != p:
        changed.append({"kernel": n, "parent": p, "candidate": c})
summ = lambda g: {k: g.get(k) for k in ("passed", "kernels_checked", "max_registers", "max_smem_bytes", "total_spill_stores", "total_spill_loads", "total_stack_bytes")}
res = {"parent": summ(gp), "candidate": summ(gc), "unique_kernels_parent": len(kp), "unique_kernels_candidate": len(kc),
       "kernels_only_in_candidate": sorted(set(kc) - set(kp)), "kernels_only_in_parent": sorted(set(kp) - set(kc)),
       "new_spilling_kernels": new_spill, "kernels_with_more_spill_or_stack": worse, "resource_changed_kernels": changed,
       "max_smem_ok": (gc.get("max_smem_bytes") or 0) <= 101376,
       "tier0_delta_pass": not new_spill and not worse and (gc.get("max_smem_bytes") or 0) <= 101376,
       "method": "compile_stage.py check-ptxas on both full sm_120a build logs (nvcc 13.0.88); per-kernel max over entries; anon-namespace hashes normalized"}
out.write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps({k: res[k] for k in ("parent", "candidate", "tier0_delta_pass")}), "changed", len(changed), "worse", len(worse), "new", len(new_spill))
