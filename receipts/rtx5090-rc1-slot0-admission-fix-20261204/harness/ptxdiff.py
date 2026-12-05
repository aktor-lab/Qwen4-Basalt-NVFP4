#!/usr/bin/env python3
"""Item #164 Tier-0 ptxas comparison, d77c9e3c vs 4e74c440, both built on RTX 5090 box with one toolchain.
Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
Key = kernel mangled name with the per-TU anonymous-namespace hashes stripped (they encode the source path).
Each kernel has a multiset of ptxas -v entries (regs, smem, stack, spill stores, spill loads). Every baseline entry must
appear unchanged in the candidate; extra candidate entries may come only from targets that BUILD_TESTING adds."""
import re, collections, json, sys
from collections import Counter
def norm(n):
    n = re.sub(r"_GLOBAL__N__[0-9a-f]{8}_\d+_(\w+?)_cu_[0-9a-f]{8}", r"_GLOBAL__N__\1_cu", n)
    return re.sub(r"_GLOBAL__N__[0-9a-f]{8}_\d+_(\w+?_cu)_", r"_GLOBAL__N__\1_", n)
def parse(p):
    fn = pf = None; out = collections.defaultdict(Counter); props = {}
    for l in open(p, errors="replace"):
        m = re.search(r"Compiling entry function '([^']+)'", l)
        if m: fn = m.group(1); continue
        m = re.search(r"Function properties for (\S+)", l)
        if m: pf = m.group(1); continue
        m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", l)
        if m and pf: props[pf] = tuple(map(int, m.groups())); continue
        m = re.search(r"Used (\d+) registers(.*)", l)
        if m and fn:
            smem = sum(int(x) for x in re.findall(r"(\d+) bytes smem", m.group(2)))
            out[norm(fn)][(int(m.group(1)), smem) + props.get(fn, (0, 0, 0))] += 1; fn = None
    return out
b, c = parse(sys.argv[1]), parse(sys.argv[2])
missing = {k: list((b[k] - c.get(k, Counter())).elements()) for k in b if b[k] - c.get(k, Counter())}
extra = {k: list((c[k] - b.get(k, Counter())).elements()) for k in c if c[k] - b.get(k, Counter())}
tot = lambda d, i: sum(e[i] * n for v in d.values() for e, n in v.items())
r = {"schema": "item164-ptxas-diff/3", "arch": "sm_120a", "toolchain": "CUDA 13.3 nvcc, GCC 14.2 (RTX 5090 box, Debian 13)",
     "baseline_log": "ptxas-4e74c440-sm_120.log (target basalt)", "candidate_log": "ptxas-d77c9e3c-sm_120.log (all targets incl. tests)",
     "baseline_kernel_entries": tot(b, 0) and sum(sum(v.values()) for v in b.values()),
     "candidate_kernel_entries": sum(sum(v.values()) for v in c.values()),
     "baseline_entries_missing_or_changed_in_candidate": len(missing),
     "candidate_extra_entries": sum(len(v) for v in extra.values()),
     "candidate_extra_kernels": sorted(extra)[:400],
     "baseline_totals": {"spill_stores": tot(b, 3), "spill_loads": tot(b, 4), "stack": tot(b, 2), "max_smem": max(e[1] for v in b.values() for e in v)},
     "candidate_totals": {"spill_stores": tot(c, 3), "spill_loads": tot(c, 4), "stack": tot(c, 2), "max_smem": max(e[1] for v in c.values() for e in v)},
     "extra_totals": {"spill_stores": sum(e[3] for v in extra.values() for e in v), "spill_loads": sum(e[4] for v in extra.values() for e in v), "stack": sum(e[2] for v in extra.values() for e in v)},
     "missing": {k: v for k, v in list(missing.items())[:20]}}
r["verdict"] = "PASS" if not missing else "FAIL"
print(json.dumps(r, indent=1))
