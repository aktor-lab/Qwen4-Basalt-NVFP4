#!/usr/bin/env python3
"""Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
Item #64 Tier-1 exact greedy parity on system-a (RTX 5090, sm_120).
Compares candidate 6fea45931921 against baseline 6bd4e4148035 across:
  - spec0 (--spec 0)
  - dflash2_ext (--spec 8 --dflash2 /home/lasse/models/RadixArk--Qwen4-35B-A3B-Dflash2)
  - drafter_dflash2 (--spec 8 --drafter dflash2)
Runs 6 consecutive position-zero solo GEN requests on reused solo slot:
  ["conv", "struct", "prose", "conv", "prose", "struct"]
to exercise zero_slot reuse and verify exact token-ID parity.
"""
import fcntl, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path("/home/lasse/qwen4-work/item64-screen")
FIX = Path("/home/lasse/qwen4-work/lane3-dflash2/fixtures")
LOCK = Path("/home/lasse/qwen4-work/wave3/gpu.lock")
MODEL = "/home/lasse/models/Qwen4-35B-A3B-NVFP4.basalt"
PROFILE = "/home/lasse/qwen4-work/qwen4exp-40x256.prof"
DF2_DIR = "/home/lasse/models/RadixArk--Qwen4-35B-A3B-Dflash2"

REF_BIN = str(ROOT / "bins/basalt-ref-6bd4e414")
CAND_BIN = str(ROOT / "bins/basalt-cand-6fea4593")

EXP_STR = "a3b_down_stream_min=65,df2_max_t=40,df2_solo_policy=0,q80p_2048=1"
SEQ = ["conv", "struct", "prose", "conv", "prose", "struct"]
N_TOK = 128

MODES = [
    ("spec0", ["--spec", "0"]),
    ("dflash2_ext", ["--spec", "8", "--dflash2", DF2_DIR]),
    ("drafter_dflash2", ["--spec", "8", "--drafter", "dflash2"]),
]

def check_gpu_idle():
    busy = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
        capture_output=True, text=True, check=True
    ).stdout.strip()
    if busy:
        raise RuntimeError(f"GPU busy before run: {busy}")

def run_session(tag, binary, mode_flags):
    out = ROOT / "parity" / tag
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        binary, "--serve",
        "--model", MODEL,
        "--max-context", "8192",
        "--kv", "int8",
        "--ple-io", "direct",
        "--expert-cache", "10240",
        "--expert-profile", PROFILE,
        "--resident-experts",
        "--adapt-swaps", "0",
        "--peer-adapt-swaps", "0",
        "--prompt-cache", "0",
        "--ram-reserve-mib", "4096",
        "--vram-reserve-mib", "1024",
        "--pool-workers", "4",
        "--prefill-cpu-share", "0",
        "--checkpoint-pool-mib", "0",
        "--eos-ids", "2147483647",
        "--max-running", "1",
        "--deterministic-parity",
        "--exp", EXP_STR,
    ] + mode_flags
    (out / "cmd.json").write_text(json.dumps(cmd, indent=2) + "\n")
    check_gpu_idle()
    t0 = time.monotonic()
    rows = []
    with open(LOCK, "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        err_f = (out / "engine.log").open("w")
        wire_f = (out / "wire.log").open("w", buffering=1)
        proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err_f,
            bufsize=1, text=True
        )
        def readline():
            s = proc.stdout.readline()
            if not s:
                raise RuntimeError(f"engine exited early rc={proc.poll()}")
            wire_f.write(s)
            if s.startswith(("ERR", "BWAIT")):
                raise RuntimeError(f"engine error: {s.strip()}")
            return s.strip().split()
        try:
            while readline()[:1] != ["READY"]:
                pass
            for idx, name in enumerate(SEQ):
                prompt_ids = (FIX / f"{name}.ids").read_text().strip()
                t_req = time.monotonic()
                proc.stdin.write(f"GEN {N_TOK} temperature=0 seed=42 {prompt_ids}\n")
                proc.stdin.flush()
                ids = []
                done_tok = None
                while True:
                    toks = readline()
                    if toks[:1] == ["T"]:
                        ids.extend(map(int, toks[1:]))
                    elif toks[:1] == ["DONE"]:
                        done_tok = toks
                        break
                rows.append({
                    "i": idx,
                    "prompt": name,
                    "n_tokens": len(ids),
                    "elapsed_s": round(time.monotonic() - t_req, 3),
                    "done": done_tok,
                    "ids": ids,
                })
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            err_f.close()
            wire_f.close()
    elapsed = round(time.monotonic() - t0, 2)
    (out / "rows.json").write_text(json.dumps(rows, indent=1) + "\n")
    return rows, elapsed

def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i, x, y
    if len(a) != len(b):
        return min(len(a), len(b)), len(a), len(b)
    return None

def main():
    summary = {"exp": EXP_STR, "sequence": SEQ, "n_tokens": N_TOK, "modes": {}, "passed": True}
    spec0_ref_rows = None
    for mode_name, mode_flags in MODES:
        print(f"=== MODE: {mode_name} ===", flush=True)
        try:
            ref_rows, ref_s = run_session(f"ref-{mode_name}", REF_BIN, mode_flags)
        except Exception as e:
            print(f"REF {mode_name} ERROR: {e}", flush=True)
            summary["modes"][mode_name] = {"status": "ref_error", "error": str(e)}
            summary["passed"] = False
            break
        try:
            cand_rows, cand_s = run_session(f"cand-{mode_name}", CAND_BIN, mode_flags)
        except Exception as e:
            print(f"CAND {mode_name} ERROR: {e}", flush=True)
            summary["modes"][mode_name] = {"status": "cand_error", "error": str(e)}
            summary["passed"] = False
            break

        if mode_name == "spec0":
            spec0_ref_rows = ref_rows

        mode_res = {
            "ref_elapsed_s": ref_s,
            "cand_elapsed_s": cand_s,
            "requests": [],
            "zero_slot_self_check": [],
            "vs_spec0_ref": [],
            "passed": True,
        }
        # Compare cand vs ref on every request
        for r_ref, r_cand in zip(ref_rows, cand_rows):
            d = first_diff(r_cand["ids"], r_ref["ids"])
            ok = (d is None) and (len(r_cand["ids"]) == N_TOK)
            entry = {
                "i": r_cand["i"],
                "prompt": r_cand["prompt"],
                "n_cand": len(r_cand["ids"]),
                "n_ref": len(r_ref["ids"]),
                "match": ok,
                "first_diff": d,
            }
            mode_res["requests"].append(entry)
            if not ok:
                mode_res["passed"] = False

        # Check zero_slot reuse consistency within cand (repeat prompts match first occurrence)
        seen = {}
        for r_cand in cand_rows:
            p = r_cand["prompt"]
            if p in seen:
                d = first_diff(r_cand["ids"], seen[p])
                ok = (d is None)
                mode_res["zero_slot_self_check"].append({"i": r_cand["i"], "prompt": p, "match": ok, "first_diff": d})
                if not ok:
                    mode_res["passed"] = False
            else:
                seen[p] = r_cand["ids"]

        # Compare cand against spec0 ref too
        if spec0_ref_rows is not None:
            for r_s0, r_cand in zip(spec0_ref_rows, cand_rows):
                d = first_diff(r_cand["ids"], r_s0["ids"])
                ok = (d is None)
                mode_res["vs_spec0_ref"].append({"i": r_cand["i"], "prompt": r_cand["prompt"], "match": ok, "first_diff": d})
                if not ok:
                    mode_res["passed"] = False

        summary["modes"][mode_name] = mode_res
        matched = sum(r["n_cand"] for r in mode_res["requests"] if r["match"])
        total = N_TOK * len(SEQ)
        print(f"MODE {mode_name}: {matched}/{total} exact match (ref={ref_s}s cand={cand_s}s) -> {'PASS' if mode_res['passed'] else 'FAIL'}", flush=True)
        if not mode_res["passed"]:
            summary["passed"] = False
            print("MISMATCH DETAILS:", json.dumps(mode_res, indent=2), flush=True)
            break

    (ROOT / "parity" / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("OVERALL TIER-1 PARITY:", "PASS" if summary["passed"] else "FAIL", flush=True)
    sys.exit(0 if summary["passed"] else 1)

if __name__ == "__main__":
    main()
