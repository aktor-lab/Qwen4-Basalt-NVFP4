#!/usr/bin/env python3
"""Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)."""
import fcntl, json, subprocess, sys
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
BNAMES = ["conv", "struct", "prose", "code"]
N_TOK = 128

def base_cmd(binary, mr, det, mode_flags):
    cmd = [
        binary, "--serve", "--model", MODEL, "--max-context", "8192",
        "--kv", "int8", "--ple-io", "direct", "--expert-cache", "10240",
        "--expert-profile", PROFILE, "--resident-experts",
        "--adapt-swaps", "0", "--peer-adapt-swaps", "0", "--prompt-cache", "0",
        "--ram-reserve-mib", "4096", "--vram-reserve-mib", "1024",
        "--pool-workers", "4", "--prefill-cpu-share", "0",
        "--checkpoint-pool-mib", "0", "--eos-ids", "2147483647",
        "--max-running", str(mr), "--exp", EXP_STR,
    ] + mode_flags
    if det:
        cmd.append("--deterministic-parity")
    return cmd

def run_solo(tag, binary, mr, det, mode_flags):
    out = ROOT / "parity" / tag
    if (out / "rows.json").exists():
        return json.loads((out / "rows.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    cmd = base_cmd(binary, mr, det, mode_flags)
    (out / "cmd.json").write_text(json.dumps(cmd, indent=2) + "\n")
    rows = []
    with open(LOCK, "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        err_f = (out / "engine.log").open("w")
        wire_f = (out / "wire.log").open("w", buffering=1)
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err_f, bufsize=1, text=True)
        def readline():
            s = proc.stdout.readline()
            if not s:
                raise RuntimeError(f"engine exited early rc={proc.poll()}")
            wire_f.write(s)
            if s.startswith(("ERR", "BWAIT")):
                raise RuntimeError(s.strip())
            return s.strip().split()
        try:
            while readline()[:1] != ["READY"]:
                pass
            for idx, name in enumerate(SEQ):
                pid = (FIX / f"{name}.ids").read_text().strip()
                proc.stdin.write(f"GEN {N_TOK} temperature=0 seed=42 {pid}\n")
                proc.stdin.flush()
                ids = []
                while True:
                    t = readline()
                    if t[:1] == ["T"]: ids.extend(map(int, t[1:]))
                    elif t[:1] == ["DONE"]: break
                rows.append({"i": idx, "prompt": name, "ids": ids})
        finally:
            proc.terminate()
            try: proc.wait(timeout=5)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait()
            err_f.close(); wire_f.close()
    (out / "rows.json").write_text(json.dumps(rows, indent=1) + "\n")
    return rows

def run_batch(tag, binary, mode_flags):
    out = ROOT / "parity" / tag
    if (out / "rows.json").exists():
        return json.loads((out / "rows.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    cmd = base_cmd(binary, 8, False, mode_flags)
    (out / "cmd.json").write_text(json.dumps(cmd, indent=2) + "\n")
    rows = {n: [] for n in BNAMES}
    with open(LOCK, "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        err_f = (out / "engine.log").open("w")
        wire_f = (out / "wire.log").open("w", buffering=1)
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err_f, bufsize=1, text=True)
        def readline():
            s = proc.stdout.readline()
            if not s:
                raise RuntimeError(f"engine exited early rc={proc.poll()}")
            wire_f.write(s)
            if s.startswith(("ERR", "BWAIT")):
                raise RuntimeError(s.strip())
            return s.strip().split()
        try:
            while readline()[:1] != ["READY"]:
                pass
            for i, name in enumerate(BNAMES):
                hold = " more=1" if i < len(BNAMES) - 1 else ""
                pid = (FIX / f"{name}.ids").read_text().strip()
                proc.stdin.write(f"BGEN {i} {N_TOK} temperature=0 seed=42{hold} {pid}\n")
                proc.stdin.flush()
            finished = set()
            first = []
            while len(finished) < len(BNAMES):
                t = readline()
                if t[:1] == ["T"]: first.extend(map(int, t[1:]))
                elif t[:1] == ["BADM"]:
                    rows[BNAMES[int(t[1])]].extend(first)
                    first = []
                elif t[:1] == ["BT"]: rows[BNAMES[int(t[1])]].extend(map(int, t[2:]))
                elif t[:1] == ["BDONE"]: finished.add(int(t[1]))
        finally:
            proc.terminate()
            try: proc.wait(timeout=5)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait()
            err_f.close(); wire_f.close()
    (out / "rows.json").write_text(json.dumps(rows, indent=1) + "\n")
    return rows

def fdiff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y: return (i, x, y)
    if len(a) != len(b): return (min(len(a), len(b)), len(a), len(b))
    return None

def main():
    res = {}
    p = subprocess.run(base_cmd(CAND_BIN, 1, True, ["--spec", "8", "--drafter", "dflash2"]),
                       capture_output=True, text=True)
    res["drafter_dflash2_cand_stderr"] = p.stderr.strip()
    print("CAND --drafter dflash2:", p.returncode, p.stderr.strip().splitlines()[-1] if p.stderr.strip() else "")

    r_ref = run_solo("ref-mtp-det", REF_BIN, 1, True, ["--spec", "8", "--drafter", "mtp"])
    r_cand = run_solo("cand-mtp-det", CAND_BIN, 1, True, ["--spec", "8", "--drafter", "mtp"])
    diffs = [fdiff(c["ids"], r["ids"]) for c, r in zip(r_cand, r_ref)]
    ok = all(d is None for d in diffs)
    m = sum(len(c["ids"]) for c, d in zip(r_cand, diffs) if d is None)
    tot = N_TOK * len(SEQ)
    res["mtp_det"] = {"passed": ok, "matched": m, "total": tot, "diffs": diffs}
    print(f"MTP det solo+zero_slot: {m}/{tot} -> {'PASS' if ok else 'FAIL'}")

    r_ref = run_solo("ref-dflash2_ext-mr8", REF_BIN, 8, False, ["--spec", "8", "--dflash2", DF2_DIR])
    r_cand = run_solo("cand-dflash2_ext-mr8", CAND_BIN, 8, False, ["--spec", "8", "--dflash2", DF2_DIR])
    diffs = [fdiff(c["ids"], r["ids"]) for c, r in zip(r_cand, r_ref)]
    ok = all(d is None for d in diffs)
    m = sum(len(c["ids"]) for c, d in zip(r_cand, diffs) if d is None)
    res["dflash2_ext_mr8_reset"] = {"passed": ok, "matched": m, "total": tot, "diffs": diffs}
    print(f"dflash2_ext mr=8 solo+zero_slot: {m}/{tot} -> {'PASS' if ok else 'FAIL'}")

    for mname, mflags in [("spec0", ["--spec", "0"]), ("dflash2_ext", ["--spec", "8", "--dflash2", DF2_DIR])]:
        b_ref = run_batch(f"ref-{mname}-batch4", REF_BIN, mflags)
        b_cand = run_batch(f"cand-{mname}-batch4", CAND_BIN, mflags)
        diffs = {n: fdiff(b_cand[n], b_ref[n]) for n in BNAMES}
        ok = all(d is None for d in diffs.values())
        matched = sum(len(b_cand[n]) for n in BNAMES if diffs[n] is None)
        btot = N_TOK * len(BNAMES)
        res[f"{mname}_batch4"] = {"passed": ok, "matched": matched, "total": btot, "diffs": diffs}
        print(f"{mname} batch c=4 (conv/struct/prose/code): {matched}/{btot} -> {'PASS' if ok else 'FAIL'}")

    (ROOT / "parity" / "summary_ext.json").write_text(json.dumps(res, indent=2) + "\n")
    all_ok = all(v.get("passed", True) for v in res.values() if isinstance(v, dict) and "passed" in v)
    print("OVERALL EXT PARITY:", "PASS" if all_ok else "FAIL")
    sys.exit(0 if all_ok else 1)

if __name__ == "__main__":
    main()
