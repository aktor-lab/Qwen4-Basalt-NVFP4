#!/usr/bin/env python3
"""Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
Item #88 Tier-1 exact greedy parity on RTX PRO 4500 box (RTX PRO 4500 Blackwell 32 GB, sm_120).
Candidate 1a4c7f07 (QSA int8 2-block prompt attention) vs baseline 6fea4593.
Per mode: baseline A/A (ref-a, ref-b) then candidate. Sequence on one reused solo slot includes
two calibrated 32768-token prompts that take the long int8 QSA prompt-attention path.
"""
import fcntl, json, subprocess, sys, time
from pathlib import Path

ROOT = Path("./qwen4-basalt/item88-qsa2blk")
QB = Path("./qwen4-basalt")
LOCK = ROOT / "gpu.lock"
MODEL = str(QB / "Qwen4-35B-A3B-NVFP4.basalt")
PROFILE = str(QB / "qwen4exp-40x256.prof")
DF2_DIR = str(QB / "dflash2")
REF_BIN = str(ROOT / "bin/basalt-base-6fea4593")
CAND_BIN = str(ROOT / "bin/basalt-cand-1a4c7f07")
EXP_STR = "a3b_down_stream_min=65,q80p_2048=1,df2_max_t=8,df2_solo_policy=0"
SEQ = ["conv", "struct", "32k", "prose", "code", "conv", "32k", "prose", "struct"]
FILES = {"32k": ROOT / "fixtures/32k.ids", "conv": QB / "basalt-src/data/bench/conv.ids",
         "struct": QB / "basalt-src/data/bench/struct.ids", "prose": QB / "basalt-src/data/bench/prose.ids",
         "code": QB / "cache/code.ids"}
N_TOK = 128
MAX_CTX = "34816"
MODES = [
    ("spec0", ["--spec", "0"]),
    ("dflash2_ext", ["--spec", "8", "--drafter", "dflash2", "--dflash2", DF2_DIR]),
]

def fixture(name):
    p = FILES[name]
    return ",".join(p.read_text().replace(",", " ").split())

def run_session(tag, binary, mode_flags):
    out = ROOT / "parity" / tag
    out.mkdir(parents=True, exist_ok=True)
    cmd = [binary, "--serve", "--model", MODEL, "--max-context", MAX_CTX, "--kv", "int8",
           "--ple-io", "direct", "--expert-cache", "10240", "--expert-profile", PROFILE,
           "--resident-experts", "--adapt-swaps", "0", "--peer-adapt-swaps", "0",
           "--prompt-cache", "0", "--ram-reserve-mib", "4096", "--vram-reserve-mib", "1024",
           "--pool-workers", "4", "--prefill-cpu-share", "0", "--checkpoint-pool-mib", "0",
           "--eos-ids", "2147483647", "--max-running", "1", "--deterministic-parity",
           "--exp", EXP_STR] + mode_flags
    (out / "cmd.json").write_text(json.dumps(cmd, indent=2) + "\n")
    # GPU admission is handled by desktop-gpu (desktop compositor/browser processes are always present on this host)
    t0 = time.monotonic(); rows = []
    with open(LOCK, "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        err_f = (out / "engine.log").open("w"); wire_f = (out / "wire.log").open("w", buffering=1)
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err_f, bufsize=1, text=True)
        def readline():
            s = proc.stdout.readline()
            if not s:
                raise RuntimeError(f"engine exited early rc={proc.poll()}")
            wire_f.write(s if len(s) < 4000 else s[:4000] + "...\n")
            if s.startswith(("ERR", "BWAIT")):
                raise RuntimeError(f"engine error: {s.strip()}")
            return s.strip().split()
        try:
            while readline()[:1] != ["READY"]:
                pass
            if "expert cache 10240 slots," not in (out / "engine.log").read_text():
                raise RuntimeError(f"unexpected expert cache residency in {tag}")
            for idx, name in enumerate(SEQ):
                ids_s = fixture(name)
                n_prompt = ids_s.count(",") + 1
                t_req = time.monotonic()
                proc.stdin.write(f"GEN {N_TOK} temperature=0 seed=42 {ids_s}\n"); proc.stdin.flush()
                ids = []
                while True:
                    t = readline()
                    if t[:1] == ["T"]:
                        ids.extend(map(int, t[1:]))
                    elif t[:1] == ["DONE"]:
                        done = t; break
                rows.append({"i": idx, "prompt": name, "prompt_tokens": n_prompt, "n_tokens": len(ids),
                             "elapsed_s": round(time.monotonic() - t_req, 3), "done": done, "ids": ids})
                print(f"  {tag} {name} p={n_prompt} n={len(ids)} {rows[-1]['elapsed_s']}s", flush=True)
        finally:
            proc.terminate()
            try: proc.wait(timeout=10)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait()
            err_f.close(); wire_f.close()
    (out / "rows.json").write_text(json.dumps(rows, indent=1) + "\n")
    return rows, round(time.monotonic() - t0, 2)

def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y: return [i, x, y]
    return None if len(a) == len(b) else [min(len(a), len(b)), len(a), len(b)]

def compare(a_rows, b_rows):
    res = []
    for ra, rb in zip(a_rows, b_rows):
        d = first_diff(rb["ids"], ra["ids"])
        res.append({"i": rb["i"], "prompt": rb["prompt"], "prompt_tokens": rb["prompt_tokens"],
                    "n": len(rb["ids"]), "match": d is None and len(rb["ids"]) == N_TOK, "first_diff": d})
    return res

def main():
    summary = {"candidate": "1a4c7f073aabe5f684a9faf156c2b479f0999675", "baseline": "6fea45931921c69e71ea48935dcafc3044f28420",
               "exp": EXP_STR, "sequence": SEQ, "n_tokens": N_TOK, "max_context": MAX_CTX, "modes": {}, "passed": True}
    spec0_ref = None
    for mode, flags in MODES:
        print(f"=== MODE {mode} ===", flush=True)
        try:
            ra, sa = run_session(f"ref-a-{mode}", REF_BIN, flags)
            rb, sb = run_session(f"ref-b-{mode}", REF_BIN, flags)
            rc, sc = run_session(f"cand-{mode}", CAND_BIN, flags)
        except Exception as e:
            summary["modes"][mode] = {"status": "error", "error": str(e)}; summary["passed"] = False
            print("ERROR", mode, e, flush=True); break
        if mode == "spec0": spec0_ref = ra
        m = {"elapsed_s": {"ref_a": sa, "ref_b": sb, "cand": sc},
             "baseline_aa": compare(ra, rb), "cand_vs_ref": compare(ra, rc),
             "cand_vs_spec0_ref": compare(spec0_ref, rc) if spec0_ref else None}
        seen = {}; zs = []
        for r in rc:
            if r["prompt"] in seen:
                zs.append({"i": r["i"], "prompt": r["prompt"], "match": first_diff(r["ids"], seen[r["prompt"]]) is None})
            else: seen[r["prompt"]] = r["ids"]
        m["zero_slot_self_check"] = zs
        m["aa_passed"] = all(x["match"] for x in m["baseline_aa"])
        m["passed"] = all(x["match"] for x in m["cand_vs_ref"]) and all(x["match"] for x in zs) and \
            (m["cand_vs_spec0_ref"] is None or all(x["match"] for x in m["cand_vs_spec0_ref"]))
        m["matched_tokens"] = sum(x["n"] for x in m["cand_vs_ref"] if x["match"])
        m["total_tokens"] = N_TOK * len(SEQ)
        summary["modes"][mode] = m
        print(f"MODE {mode}: A/A={'PASS' if m['aa_passed'] else 'FAIL'} cand {m['matched_tokens']}/{m['total_tokens']} -> {'PASS' if m['passed'] else 'FAIL'}", flush=True)
        if not m["passed"]:
            summary["passed"] = False; print(json.dumps(m, indent=1), flush=True); break
    (ROOT / "parity" / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("OVERALL TIER-1 PARITY:", "PASS" if summary["passed"] else "FAIL", flush=True)
    sys.exit(0 if summary["passed"] else 1)

if __name__ == "__main__":
    main()
