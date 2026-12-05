#!/usr/bin/env python3
"""Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
Item #292: nsys kernel-launch proof for CR-1 59d80849 on the 170-SM RTX 5090 (sm_120a).
Per arm (A, B1, B2, B12) x mode (spec0, spec8 DFlash2): one raw --serve session under
`nsys profile --trace=cuda --cuda-graph-trace=node` (graph-replayed kernels are traced per node), workload =
solo 8K GEN 64 + BGEN width 4 + BGEN width 8 (64 tokens each), then QUIT. Kernel instance counts come from
`nsys stats --report cuda_gpu_kern_sum`. Zero builds, stock clocks.
"""
import csv
import io
import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import parity_item292 as P  # noqa: E402

NSYS = "/usr/local/bin/nsys"
OUT = P.ROOT / "nsys"
N_TOK = 64
PATTERNS = {
    "dense_tc_one_splitk_kernel": r"dense_tc_one_splitk_kernel\b",
    "dense_tc_one_splitk_reduce_kernel": r"dense_tc_one_splitk_reduce_kernel\b",
    "dense_tc_one_kernel<14,16> (Q6_K NW=16)": r"dense_tc_one_kernel<(?:\(int\))?14,\s*(?:\(int\))?16>",
    "dense_tc_one_kernel<14,24> (Q6_K NW=24 std)": r"dense_tc_one_kernel<(?:\(int\))?14,\s*(?:\(int\))?24>",
    "dense_tc_one_kernel<*> (all)": r"dense_tc_one_kernel<",
    "gates_wide_kernel<8>": r"gates_wide_kernel<(?:\(int\))?8>",
    "gates_kernel<8>": r"(?<!wide_)(?<!gdn_)gates_kernel<(?:\(int\))?8>",
}


def session(tag, arm, mode_flags):
    out = OUT / tag
    out.mkdir(parents=True, exist_ok=True)
    rep = out / "report"
    if (out / "kern_sum.csv").exists():
        return
    binary, exp_str = P.ARMS[arm]
    cmd = [NSYS, "profile", "--trace=cuda", "--cuda-graph-trace=node", "--sample=none", "--cpuctxsw=none",
           "--force-overwrite=true", "-o", str(rep), binary, "--serve", "--model", P.MODEL,
           "--max-context", str(P.CTX + 512), "--max-running", "8"] + P.COMMON + ["--exp", exp_str] + mode_flags
    (out / "cmd.json").write_text(json.dumps(cmd, indent=2) + "\n")
    err = (out / "engine.log").open("w")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, bufsize=1, text=True)
    wire = (out / "wire.log").open("w", buffering=1)

    def readline():
        s = proc.stdout.readline()
        if not s:
            raise RuntimeError(f"{tag}: engine exited rc={proc.wait()}")
        wire.write(s if len(s) < 2000 else s[:2000] + "...\n")
        if s.startswith("ERR"):
            raise RuntimeError(f"{tag}: {s.strip()}")
        return s.strip().split()

    while readline()[:1] != ["READY"]:
        pass
    proc.stdin.write(f"GEN {N_TOK} temperature=0 seed=42 {P.FIX[0]}\n")
    proc.stdin.flush()
    while readline()[:1] != ["DONE"]:
        pass
    for w in (4, 8):
        for k in range(w):
            hold = " more=1" if k < w - 1 else ""
            proc.stdin.write(f"BGEN {k} {N_TOK} temperature=0 seed=42{hold} {P.FIX[k]}\n")
        proc.stdin.flush()
        done = 0
        while done < w:
            t = readline()
            if t[:1] == ["BDONE"]:
                done += 1
            elif t[:1] == ["BWAIT"]:
                raise RuntimeError(f"{tag}: BWAIT at width {w}")
    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    proc.stdin.close()
    rest = proc.stdout.read()
    wire.write(rest)
    rc = proc.wait(timeout=600)
    err.close()
    wire.close()
    if rc != 0 or not Path(str(rep) + ".nsys-rep").exists():
        raise RuntimeError(f"{tag}: nsys rc={rc}, report missing")
    st = subprocess.run([NSYS, "stats", "--report", "cuda_gpu_kern_sum", "--format", "csv", "--force-export=true",
                         "-o", str(out / "kern"), str(rep) + ".nsys-rep"], capture_output=True, text=True)
    (out / "stats.log").write_text(st.stdout + st.stderr)
    produced = sorted(out.glob("kern*cuda_gpu_kern_sum*.csv"))
    if not produced:
        raise RuntimeError(f"{tag}: nsys stats produced no csv: {st.stderr[-800:]}")
    produced[0].rename(out / "kern_sum.csv")
    sq = Path(str(rep) + ".sqlite")
    if sq.exists():
        sq.unlink()                                     # keep the .nsys-rep, drop the large sqlite export


def count(tag):
    rows = list(csv.DictReader(io.StringIO((OUT / tag / "kern_sum.csv").read_text())))
    name_key = next(k for k in rows[0] if k.strip().lower() == "name")
    inst_key = next(k for k in rows[0] if k.strip().lower() in ("instances", "num calls", "count"))
    res = {}
    for label, pat in PATTERNS.items():
        rx = re.compile(pat)
        hits = [r for r in rows if rx.search(r[name_key])]
        res[label] = {"instances": sum(int(r[inst_key]) for r in hits),
                      "names": sorted({r[name_key][:160] for r in hits})}
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    modes = {"spec0": ["--spec", "0"], "spec8": ["--spec", "8", "--dflash2", P.DF2_DIR]}
    summary = {"nsys": subprocess.run([NSYS, "--version"], capture_output=True, text=True).stdout.strip(),
               "workload": f"solo 8K GEN {N_TOK} + BGEN w4 + BGEN w8 ({N_TOK} tok each), --cuda-graph-trace=node",
               "sessions": {}}
    import fcntl
    with open(P.LOCK, "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        for mode, mf in modes.items():
            for arm in ("A", "B1", "B2", "B12"):
                tag = f"{arm}-{mode}"
                t0 = time.monotonic()
                session(tag, arm, mf)
                summary["sessions"][tag] = {"exp": P.ARMS[arm][1], "kernels": count(tag),
                                            "elapsed_s": round(time.monotonic() - t0, 1)}
                print(tag, json.dumps({k: v["instances"] for k, v in summary["sessions"][tag]["kernels"].items()}), flush=True)
    s = summary["sessions"]
    def n(tag, k):
        return s[tag]["kernels"][k]["instances"]
    proof = {}
    for mode in ("spec0", "spec8"):
        proof[mode] = {
            "A_q6k_nw24_std_launches": n(f"A-{mode}", "dense_tc_one_kernel<14,24> (Q6_K NW=24 std)"),
            "A_gates_kernel8_launches": n(f"A-{mode}", "gates_kernel<8>"),
            "B1_q6k_nw24_std_launches_left": n(f"B1-{mode}", "dense_tc_one_kernel<14,24> (Q6_K NW=24 std)"),
            "B2_gates_kernel8_launches_left": n(f"B2-{mode}", "gates_kernel<8>"),
            "A_no_new_kernels": n(f"A-{mode}", "dense_tc_one_splitk_kernel") == 0 and n(f"A-{mode}", "dense_tc_one_kernel<14,16> (Q6_K NW=16)") == 0 and n(f"A-{mode}", "gates_wide_kernel<8>") == 0,
            "B1_splitk_launches": n(f"B1-{mode}", "dense_tc_one_splitk_kernel"),
            "B1_nw16_launches": n(f"B1-{mode}", "dense_tc_one_kernel<14,16> (Q6_K NW=16)"),
            "B2_gates_wide_launches": n(f"B2-{mode}", "gates_wide_kernel<8>"),
            "B12_splitk_launches": n(f"B12-{mode}", "dense_tc_one_splitk_kernel"),
            "B12_nw16_launches": n(f"B12-{mode}", "dense_tc_one_kernel<14,16> (Q6_K NW=16)"),
            "B12_gates_wide_launches": n(f"B12-{mode}", "gates_wide_kernel<8>"),
        }
    summary["proof"] = proof
    (OUT / "nsys_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(proof, indent=1))


if __name__ == "__main__":
    main()
