#!/usr/bin/env python3
"""Item 19 Tier-0: ptxas -v per-kernel stats. Full-tree from the build logs, and the three modified CUDA TUs
recompiled one at a time (clean, uninterleaved output) for base and candidate."""
import json, re, subprocess, sys, pathlib, shlex, os
W = pathlib.Path.home() / "qwen4-work"
OUT = W / "item19"
TAGS = {"base_40b56029": "base-40b56029", "cand_6bd4e414": "cand-6bd4e414"}
TUS = ["src/prefill/fp4_dense.cu", "src/models/qwen4exp/kernels/hc_fused.cu", "src/models/qwen4exp/kernels/hc_fused_a3b.cu"]
RE_F = re.compile(r"Function properties for (\S+)")
RE_S = re.compile(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads")
RE_U = re.compile(r"Used (\d+) registers(?:.*?(\d+) bytes smem)?")
RE_ANON = re.compile(r"_GLOBAL__N__[0-9a-f]{8}_(\d+)_(\w+?)_cu_[0-9a-f]{8}")

def norm(name):  # anonymous-namespace hash differs per source path/content; keep the file stem only
    return RE_ANON.sub(lambda m: "_ANON_" + m.group(2) + "_", name)

def parse(text):
    k = {}; cur = None
    for line in text.splitlines():
        m = RE_F.search(line)
        if m: cur = norm(m.group(1)); k.setdefault(cur, {}); continue
        m = RE_S.search(line)
        if m and cur is not None and "stack" not in k[cur]:
            k[cur].update(stack=int(m.group(1)), spill_st=int(m.group(2)), spill_ld=int(m.group(3))); continue
        m = RE_U.search(line)
        if m and cur is not None and "regs" not in k[cur]:
            k[cur].update(regs=int(m.group(1)), smem=int(m.group(2) or 0))
    return k

def summarize(k):
    sp = {n: v for n, v in k.items() if v.get("spill_st", 0) or v.get("spill_ld", 0)}
    return {"n_kernels": len(k), "max_smem_bytes": max((v.get("smem", 0) for v in k.values()), default=0),
            "max_stack_bytes": max((v.get("stack", 0) for v in k.values()), default=0),
            "n_spill_kernels": len(sp), "spill_store_bytes": sum(v["spill_st"] for v in sp.values()),
            "spill_load_bytes": sum(v["spill_ld"] for v in sp.values())}

res = {"toolchain": subprocess.run(["/usr/local/cuda/bin/nvcc", "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1],
       "smem_cap_bytes": 99 * 1024, "full_tree": {}, "modified_tus": {}}
per_tu = {}
for label, tag in TAGS.items():
    full = parse((OUT / f"build-{tag}.log").read_text(errors="replace"))
    res["full_tree"][label] = summarize(full)
    bld = W / f"build-item19-{tag}"
    cc = json.loads((bld / "compile_commands.json").read_text())
    per_tu[label] = {}
    for tu in TUS:
        ents = [e for e in cc if e["file"].endswith("/" + tu)]
        assert ents, tu
        kern = {}
        for i, e in enumerate(ents):
            args = shlex.split(e["command"])
            if args[0].endswith("ccache"): args = args[1:]          # real compile, no cache
            o = args.index("-o"); args[o + 1] = f"/tmp/item19-tier0-{label}-{i}.o"
            p = subprocess.run(args, cwd=e["directory"], capture_output=True, text=True)
            if p.returncode != 0: sys.exit(f"compile failed {label} {tu}: {p.stderr[-2000:]}")
            (OUT / f"ptxas-{tag}-{pathlib.Path(tu).stem}-{i}.log").write_text(p.stderr)
            os.unlink(args[o + 1])
            kern.update(parse(p.stderr))
        per_tu[label][tu] = kern
gate = True
for tu in TUS:
    b, c = per_tu["base_40b56029"][tu], per_tu["cand_6bd4e414"][tu]
    worse = {}
    for n, v in c.items():
        bv = b.get(n)
        bad_abs = v["stack"] or v["spill_st"] or v["spill_ld"]
        reg = bv is not None and (v["stack"] > bv["stack"] or v["spill_st"] > bv["spill_st"] or v["spill_ld"] > bv["spill_ld"])
        if bad_abs or reg: worse[n] = {"cand": v, "base": bv}
    s = {"base": summarize(b), "cand": summarize(c), "new_kernels": len(set(c) - set(b)), "removed_kernels": len(set(b) - set(c)),
         "cand_kernels_with_stack_or_spill_or_regression": worse}
    s["pass"] = (not worse) and s["cand"]["max_smem_bytes"] <= 99 * 1024
    gate &= s["pass"]
    res["modified_tus"][tu] = s
fb, fc = res["full_tree"]["base_40b56029"], res["full_tree"]["cand_6bd4e414"]
res["full_tree_differential"] = {k: fc[k] - fb[k] for k in fb}
res["tier0_pass"] = bool(gate and fc["max_smem_bytes"] <= 99 * 1024 and fc["n_spill_kernels"] <= fb["n_spill_kernels"]
                         and fc["spill_store_bytes"] <= fb["spill_store_bytes"] and fc["spill_load_bytes"] <= fb["spill_load_bytes"])
(OUT / "tier0_ptxas.json").write_text(json.dumps(res, indent=2) + "\n")
print(json.dumps(res, indent=2))
sys.exit(0 if res["tier0_pass"] else 1)
