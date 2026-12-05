#!/usr/bin/env python3
"""Item 19 Arm B: greedy token-ID parity, 512 tokens per request, five requests per process
(conv, struct, prose, conv, struct) so requests 4 and 5 exercise the solo zero_slot reset."""
import json, pathlib, subprocess, sys
W = pathlib.Path.home() / "qwen4-work"
MODEL = str(W / "models/Qwen4-35B-A3B-NVFP4.basalt")
DRAFTER = str(pathlib.Path.home() / "qwen4-fitq/models/RadixArk--Qwen4-35B-A3B-Dflash2")
BASE = W / "wt-item19-base-40b56029"; CAND = W / "wt-item19-cand-6bd4e414"
PROFILE = str(CAND / "data/profiles/qwen4exp-40x256.prof")
OUT = W / "item19/arm_b_parity"; OUT.mkdir(parents=True, exist_ok=True)
TOKENS = 512
ORDER = ("conv", "struct", "prose", "conv", "struct")
PROMPTS = {n: (CAND / f"data/bench/{n}.ids").read_text().strip() for n in set(ORDER)}
assert all(PROMPTS[n] == (BASE / f"data/bench/{n}.ids").read_text().strip() for n in PROMPTS)
COMMON = ["--model", MODEL, "--max-context", "8192", "--expert-profile", PROFILE, "--expert-cache", "10240",
          "--adapt-swaps", "0", "--peer-adapt-swaps", "0"]
EXTRA_COMMON = json.loads(sys.argv[1]) if len(sys.argv) > 1 else []

def run_arm(label, tree, extra):
    cmd = [str(tree / "bin/basalt"), "--serve", *COMMON, *extra]
    (OUT / f"{label}.cmd.json").write_text(json.dumps(cmd, indent=2) + "\n")
    err = open(OUT / f"{label}.err", "w")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1)
    out = []
    try:
        for line in proc.stdout:
            if line.startswith("READY"): break
        else: raise RuntimeError(f"{label}: never READY")
        for n in ORDER:
            proc.stdin.write(f"GEN {TOKENS} temperature=0 {PROMPTS[n]}\n"); proc.stdin.flush()
            got = []; done = False
            for line in proc.stdout:
                if line.startswith("T "): got.append(int(line.split()[1]))
                elif line.startswith("DONE"): done = True; break
                elif line.startswith("ERR"): raise RuntimeError(f"{label}: {line.strip()}")
            if not done: raise RuntimeError(f"{label}: engine closed stdout mid-request {n}")
            out.append(got)
        proc.stdin.write("QUIT\n"); proc.stdin.flush(); proc.wait(timeout=120)
    finally:
        for p in (proc.stdin, proc.stdout):
            try: p.close()
            except OSError: pass
        if proc.poll() is None:
            proc.terminate()
            try: proc.wait(timeout=10)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait()
        err.close()
    (OUT / f"{label}.ids.json").write_text(json.dumps(out))
    return out

def compare(ref, cand):
    diffs = []; matched = 0; total = 0
    for name, r, c in zip(ORDER, ref, cand):
        total += len(r); n = min(len(r), len(c))
        first = next((i for i in range(n) if r[i] != c[i]), None)
        if first is None and len(r) == len(c): matched += len(r)
        else:
            pos = n if first is None else first
            diffs.append({"prompt": name, "pos": pos, "len_ref": len(r), "len_cand": len(c)}); matched += pos
    return {"pass": not diffs and total == TOKENS * len(ORDER), "matched": matched, "total": total,
            "lengths_ref": [len(x) for x in ref], "lengths_cand": [len(x) for x in cand], "diffs": diffs}

def reset_ok(ids):  # request 4 == request 1 (conv), request 5 == request 2 (struct)
    return {"pass": ids[3] == ids[0] and ids[4] == ids[1] and len(ids[0]) == TOKENS and len(ids[1]) == TOKENS,
            "conv_repeat_equal": ids[3] == ids[0], "struct_repeat_equal": ids[4] == ids[1]}

DET = ["--deterministic-parity", *EXTRA_COMMON, "--spec", "8", "--dflash2", DRAFTER]
BENCH = [*DET, "--ple-io", "mapped", "--exp", "q80p_2048=1"]
report = {"tokens_per_request": TOKENS, "request_order": list(ORDER), "extra_common": EXTRA_COMMON, "arms": {}}
def finish(ok):
    report["pass"] = ok
    (OUT / "parity_report.json").write_text(json.dumps(report, indent=2) + "\n"); print(json.dumps(report, indent=2)); sys.exit(0 if ok else 1)

ref0 = run_arm("ref_40b56029_spec0", BASE, [*EXTRA_COMMON, "--spec", "0", "--ple-io", "ram"])
report["arms"]["ref_40b56029_spec0_reset"] = reset_ok(ref0)
base_det = run_arm("base_40b56029_det_dflash2", BASE, DET)
report["arms"]["base_40b56029_det_dflash2_vs_spec0"] = compare(ref0, base_det)
cand_det = run_arm("cand_6bd4e414_det_dflash2", CAND, DET)
a = report["arms"]
a["cand_6bd4e414_det_dflash2_vs_base_det"] = compare(base_det, cand_det)
a["cand_6bd4e414_det_dflash2_vs_spec0"] = compare(ref0, cand_det)
a["cand_6bd4e414_det_dflash2_zero_slot_reset"] = reset_ok(cand_det)
if not (a["cand_6bd4e414_det_dflash2_vs_base_det"]["pass"] and a["cand_6bd4e414_det_dflash2_zero_slot_reset"]["pass"]): finish(False)
base_b = run_arm("base_40b56029_det_dflash2_mapped_q80p", BASE, BENCH)
cand_b = run_arm("cand_6bd4e414_det_dflash2_mapped_q80p", CAND, BENCH)
a["cand_6bd4e414_mapped_q80p_vs_base_mapped_q80p"] = compare(base_b, cand_b)
a["cand_6bd4e414_mapped_q80p_vs_spec0"] = compare(ref0, cand_b)
a["cand_6bd4e414_mapped_q80p_zero_slot_reset"] = reset_ok(cand_b)
finish(all(v["pass"] for k, v in a.items() if k.startswith("cand_")))
