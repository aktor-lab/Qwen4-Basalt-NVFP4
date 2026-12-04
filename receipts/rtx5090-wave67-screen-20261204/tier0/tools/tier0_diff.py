#!/usr/bin/env python3
"""Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
Differential Tier-0 ptxas gate: the strict whole-binary gate (0 spill / 0 stack) is already violated by
upstream kernels in every build, so report (a) strict result, (b) smem ceiling, and (c) kernels whose
spill/stack got WORSE or are NEW-with-violation relative to a control build made by the same toolchain."""
import json, re, sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import compile_stage as cs
NORM = re.compile(r"_GLOBAL__N__[0-9a-f]+_\d+_(\w+?)_cu_[0-9a-f]{8}")
STEP = re.compile(r"\[\d+/\d+\] (?:Building \w+ object|Linking \w+ [\w ]+?) (\S+)")
def objects(path):
    """ninja prints a step's output after its status line: split the log per object file."""
    objs, cur, name = {}, [], None
    for line in open(path, errors="replace"):
        m = STEP.match(line)
        if m:
            if name: objs[name] = "".join(cur)
            name, cur = m.group(1), []
        else: cur.append(line)
    if name: objs[name] = "".join(cur)
    return {o: t for o, t in objs.items() if "ptxas info" in t}
def table(path, only=None):
    objs = objects(path)
    text = "".join(t for o, t in objs.items() if only is None or o in only)
    r = cs.parse_ptxas_resource_log(text)
    r["objects"] = sorted(objs)
    t = {}
    for k in r["kernels"]:
        n = NORM.sub(lambda m: "ANON_" + m.group(1), k["kernel"])
        o = t.setdefault(n, dict(spill=0, stack=0, smem=0, regs=0))
        o["spill"] = max(o["spill"], k["spill_stores"] + k["spill_loads"]); o["stack"] = max(o["stack"], k["stack_bytes"])
        o["smem"] = max(o["smem"], k["smem_bytes"]); o["regs"] = max(o["regs"], k["registers"])
    return r, t
common = set(objects(sys.argv[1])) & set(objects(sys.argv[2]))   # incremental logs only hold rebuilt TUs
cand_r, cand = table(sys.argv[1], common); ctrl_r, ctrl = table(sys.argv[2], common)
new_bad = sorted(n for n, v in cand.items() if n not in ctrl and (v["spill"] or v["stack"]))
worse = sorted(n for n, v in cand.items() if n in ctrl and (v["spill"] > ctrl[n]["spill"] or v["stack"] > ctrl[n]["stack"]))
better = sorted(n for n, v in cand.items() if n in ctrl and (v["spill"] < ctrl[n]["spill"] or v["stack"] < ctrl[n]["stack"]))
out = dict(
    compared_objects=sorted(common),
    strict=dict(candidate_passed=cand_r["passed"], candidate_violations=len(cand_r["violations"]), control_passed=ctrl_r["passed"], control_violations=len(ctrl_r["violations"])),
    smem=dict(candidate_max=cand_r["max_smem_bytes"], control_max=ctrl_r["max_smem_bytes"], limit=cs.BLACKWELL_MAX_SMEM_BYTES, passed=cand_r["max_smem_bytes"] <= cs.BLACKWELL_MAX_SMEM_BYTES),
    kernels=dict(candidate=len(cand), control=len(ctrl), new=len(set(cand) - set(ctrl)), removed=len(set(ctrl) - set(cand))),
    new_kernels_with_spill_or_stack=[dict(kernel=n, **cand[n]) for n in new_bad],
    worse_than_control=[dict(kernel=n, cand=cand[n], ctrl=ctrl[n]) for n in worse],
    improved_vs_control=len(better),
)
out["differential_passed"] = out["smem"]["passed"] and not new_bad and not worse
print(json.dumps(out, indent=1))
