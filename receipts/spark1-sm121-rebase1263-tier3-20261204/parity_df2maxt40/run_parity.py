import json, pathlib, subprocess, sys

MODEL = "/home/lasse/qwen4-work/models/Qwen4-35B-A3B-NVFP4.basalt"
DRAFTER = "/home/lasse/qwen4-work/models/RadixArk--Qwen4-35B-A3B-Dflash2"
PROFILE = "/home/lasse/qwen4-work/sm121-39/pinned/data/profiles/qwen4exp-40x256.prof"
FIX_DIR = pathlib.Path("/home/lasse/qwen4-work/wt-rebase-1263-40b560297b/data/bench")
BASE_BIN = "/home/lasse/qwen4-work/wt-rebase-1263-base-af7153c7/bin/basalt"
CAND_BIN = "/home/lasse/qwen4-work/wt-rebase-1263-40b560297b/bin/basalt"
OUT_DIR = pathlib.Path("/home/lasse/qwen4-work/runs/rebase-1263-tier3/parity_df2maxt40")
TOKENS = 512
NAMES = ("conv", "struct", "prose")
PROMPTS = [((FIX_DIR / f"{n}.ids").read_text().strip()) for n in NAMES]

COMMON = [
    "--model", MODEL,
    "--max-context", "8192",
    "--expert-profile", PROFILE,
    "--expert-cache", "10240",
    "--adapt-swaps", "0",
    "--peer-adapt-swaps", "0",
]

def run_arm(label, bin_path, extra):
    cmd = [bin_path, "--serve", *COMMON, *extra]
    (OUT_DIR / f"{label}.cmd.json").write_text(json.dumps(cmd, indent=2) + "\n")
    err = open(OUT_DIR / f"{label}.err", "w")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1)
    out = []
    try:
        for line in proc.stdout:
            if line.startswith("READY"):
                break
        else:
            raise RuntimeError(f"{label}: never READY")
        for ids in PROMPTS:
            proc.stdin.write(f"GEN {TOKENS} temperature=0 {ids}\n")
            proc.stdin.flush()
            got = []
            for line in proc.stdout:
                if line.startswith("T "):
                    got.append(int(line.split()[1]))
                elif line.startswith("DONE"):
                    break
                elif line.startswith("ERR"):
                    raise RuntimeError(f"{label}: {line.strip()}")
            out.append(got)
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.wait(timeout=120)
    finally:
        for p in (proc.stdin, proc.stdout):
            if p:
                try: p.close()
                except OSError: pass
        if proc.poll() is None:
            proc.terminate()
            try: proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill(); proc.wait()
        err.close()
    (OUT_DIR / f"{label}.ids.json").write_text(json.dumps(out))
    return out

def compare(ref, cand):
    diffs = []
    matched = 0
    total = 0
    for name, r, c in zip(NAMES, ref, cand):
        n = min(len(r), len(c))
        total += len(r)
        first = None
        for i in range(n):
            if r[i] != c[i]:
                first = {"prompt": name, "pos": i, "ref": r[i], "cand": c[i]}
                break
        if first is None and len(r) == len(c):
            matched += len(r)
        else:
            if first is None:
                first = {"prompt": name, "pos": n, "len_ref": len(r), "len_cand": len(c)}
            diffs.append(first)
            matched += first["pos"]
    return {"pass": len(diffs) == 0, "matched": matched, "total": total, "lengths_ref": [len(x) for x in ref], "lengths_cand": [len(x) for x in cand], "diffs": diffs}

B = ["--deterministic-parity", "--spec", "8", "--dflash2", DRAFTER, "--ple-io", "mapped", "--exp"]
ref = run_arm("ref_af7153c7_spec0", BASE_BIN, ["--spec", "0", "--ple-io", "ram"])
cand_a = run_arm("cand_40b560297b_det_default", CAND_BIN, B + ["q80p_2048=1"])
cand_b = run_arm("cand_40b560297b_det_df2maxt40", CAND_BIN, B + ["q80p_2048=1,df2_max_t=40"])
report = {
    "tokens_per_prompt": TOKENS,
    "prompts": list(NAMES),
    "champion_default_vs_af7153c7_spec0": compare(ref, cand_a),
    "df2_max_t40_vs_af7153c7_spec0": compare(ref, cand_b),
    "df2_max_t40_vs_champion_default": compare(cand_a, cand_b),
}
(OUT_DIR / "parity_report.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
sys.exit(0 if all(v["pass"] for v in report.values() if isinstance(v, dict)) else 1)
