#!/usr/bin/env python3
"""Item #278 (RTX PRO 4500 box RTX PRO 4500, 82 SMs, sm_120a): exact greedy token-ID parity of basalt-lab cea5baa9
(d72817f5 c=8 DF2-NVFP4 exactness fix + auto-DF2 default) vs RC2 parent 6278d542, toolchain-matched.

Row set = Item #253/#257: 7 solo rows (conv/struct/prose/code x 512, 8192-code/prose/structured x 256), a 4-slot
BGEN round (256) and an 8-slot BGEN round (128) = 19 rows, 4,864 tokens. One fresh `basalt --serve` (raw wire,
--deterministic-parity, --max-running 8) per leg. Every leg holds --exp a3b_down_stream_min=65,df2_max_t=8 unless noexp.
The local pack (3e69f13e) has no bundled dflash2 section, so DF2 legs use the external NVFP4 DF2 engine
(--dflash2 DIR = the engine the auto default selects); "default" legs pass no drafter/spec flag.
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""
import argparse, hashlib, json, os, signal, subprocess, sys, time
from pathlib import Path

QB = Path("./qwen4-basalt/qwen4-basalt")
H = Path.home() / "q4b-item278"
PACK = str(QB / "Qwen4-35B-A3B-NVFP4.basalt")
DF2 = str(QB / "dflash2")
PROFILE = str(QB / "qwen4exp-40x256.prof")
FIX = H / "fixtures"
EXP = "a3b_down_stream_min=65,df2_max_t=8"
BASE = ["--model", PACK, "--max-running", "8", "--max-context", "8848", "--kv", "int8", "--ple-io", "direct",
        "--expert-cache", "10240", "--expert-profile", PROFILE, "--resident-experts", "--ram-reserve-mib", "4096",
        "--vram-reserve-mib", "1024", "--pool-workers", "4", "--prefill-cpu-share", "0", "--checkpoint-pool-mib", "0",
        "--prompt-cache", "0", "--adapt-swaps", "0", "--peer-adapt-swaps", "0", "--suffix-draft", "0",
        "--eos-ids", "2147483647", "--deterministic-parity"]
EXPF = ["--exp", EXP]
LEGS = {  # name: (arm, flags)
    "B-spec0-exp": ("B", ["--spec", "0", *EXPF]),
    "B-default-exp": ("B", [*EXPF]),
    "B-df2-exp": ("B", ["--dflash2", DF2, *EXPF]),
    "B-df2s8-exp": ("B", ["--spec", "8", "--dflash2", DF2, *EXPF]),
    "B-spec0-noexp": ("B", ["--spec", "0"]),
    "B-default-noexp": ("B", []),
    "B-df2-noexp": ("B", ["--dflash2", DF2]),
    "A-spec0-exp": ("A", ["--spec", "0", *EXPF]),
    "A-df2-exp": ("A", ["--dflash2", DF2, *EXPF]),
}
REF = "B-spec0-exp"
REQUIRED = ["B-default-exp", "B-df2-exp", "B-df2s8-exp", "B-spec0-noexp", "B-default-noexp", "B-df2-noexp"]
INFO = [("A-spec0-exp", "B-spec0-exp"), ("A-df2-exp", "A-spec0-exp"), ("A-df2-exp", "B-df2-exp")]
SOLO = [("conv", 512), ("struct", 512), ("prose", 512), ("code", 512),
        ("8192-code", 256), ("8192-prose", 256), ("8192-structured", 256)]
BATCHES = [("bgen4", 256, ["conv", "struct", "prose", "code"]),
           ("bgen8", 128, ["conv", "struct", "prose", "code", "8192-code", "8192-prose", "8192-structured", "conv"])]
N_EXPECT = 4 * 512 + 3 * 256 + 4 * 256 + 8 * 128


def env():
    e = os.environ.copy()
    e.update(LD_LIBRARY_PATH=f"{QB}/overlay/lib64", CUDA_VISIBLE_DEVICES="0", XDG_CACHE_HOME=str(H / "xdg"),
             CUDA_CACHE_PATH=f"{QB}/cache/cuda")
    return e


def gpu_blockers():
    out = subprocess.check_output(["nvidia-smi", "--id=0", "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
    bad = []
    for pid in (p.strip() for p in out.splitlines() if p.strip()):
        try:
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if "--type=gpu-process" not in cmd:
            bad.append(f"{pid}:{cmd[:80]}")
    return bad


def wait_gpu_idle(timeout_s=120):
    t = time.monotonic() + timeout_s
    while time.monotonic() < t:
        if not gpu_blockers():
            return
        time.sleep(0.5)
    raise RuntimeError(f"GPU busy: {gpu_blockers()}")


def fixture(name):
    p = FIX / f"{name}.ids"
    return ",".join(t for t in p.read_text().replace("\n", ",").replace(" ", ",").split(",") if t)


def run_leg(name, binary, out_root):
    arm, extra = LEGS[name]
    out = out_root / name
    if (out / "rows.json").is_file():
        return json.loads((out / "rows.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    cmd = [binary, "--serve", *BASE, *extra]
    (out / "cmd.json").write_text(json.dumps(cmd, indent=1))
    wait_gpu_idle()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=(out / "engine.log").open("w"),
                            bufsize=1, text=True, start_new_session=True, env=env())
    wire = (out / "wire.log").open("w", buffering=1)

    def line():
        s = proc.stdout.readline()
        if not s:
            raise RuntimeError(f"{name}: engine exit {proc.poll()}: {(out / 'engine.log').read_text(errors='replace')[-1200:]}")
        wire.write(s if len(s) < 4000 else s[:4000] + "...\n")
        if s.startswith(("ERR", "BWAIT")):
            raise RuntimeError(f"{name}: {s.strip()}")
        return s.strip().split()

    def send(s):
        proc.stdin.write(s + "\n"); proc.stdin.flush()

    rows, t0 = {}, time.time()
    try:
        while line()[:1] != ["READY"]:
            pass
        rows["_ready_s"] = round(time.time() - t0, 2)
        for fx, n in SOLO:
            send(f"GEN {n} temperature=0 seed=42 {fixture(fx)}")
            ids = []
            while True:
                t = line()
                if t[:1] == ["T"]:
                    ids += list(map(int, t[1:]))
                if t[:1] == ["DONE"]:
                    rows[f"solo:{fx}"] = {"ids": ids, "done": t}
                    break
        for tag, n, fxs in BATCHES:
            for i, fx in enumerate(fxs):
                hold = " more=1" if i < len(fxs) - 1 else ""
                send(f"BGEN {i} {n} temperature=0 seed=42{hold} {fixture(fx)}")
            brows = {i: {"ids": []} for i in range(len(fxs))}
            first, finished, events = [], set(), []
            while len(finished) < len(fxs):
                t = line()
                if t[:1] == ["T"]:
                    first.extend(map(int, t[1:]))
                elif t[:1] == ["BADM"]:
                    brows[int(t[1])]["ids"].extend(first); first = []; events.append(("adm", int(t[1])))
                elif t[:1] == ["BT"]:
                    brows[int(t[1])]["ids"] += list(map(int, t[2:]))
                elif t[:1] == ["BDONE"]:
                    k = int(t[1]); finished.add(k); brows[k]["done"] = t; events.append(("done", k))
            fd = next(i for i, e in enumerate(events) if e[0] == "done")
            rows[f"_{tag}_overlap"] = len({e[1] for e in events[:fd] if e[0] == "adm"})
            for i, r in brows.items():
                rows[f"{tag}:{i}:{fxs[i]}"] = r
        rows["_wall_s"] = round(time.time() - t0, 2)
        send("QUIT")
        proc.wait(timeout=60)
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL); proc.wait()
        wire.close()
    log = (out / "engine.log").read_text(errors="replace")
    rows["_drafter_lines"] = [ln.strip()[:240] for ln in log.splitlines() if "drafter" in ln.lower()][:6]
    rows["_accept"] = [ln.strip()[:200] for ln in log.splitlines() if "drafts accepted" in ln][:3]
    (out / "rows.json").write_text(json.dumps(rows))
    return rows


def keys(r):
    return [k for k in r if not k.startswith("_")]


def flat(r):
    return [t for k in keys(r) for t in r[k]["ids"]]


def compare(res, a, b):
    cmp = {}
    for k in keys(res[a]):
        x, y = res[a][k]["ids"], res[b][k]["ids"]
        n = min(len(x), len(y))
        fd = next((i for i in range(n) if x[i] != y[i]), None if len(x) == len(y) else n)
        cmp[k] = {"equal": x == y, "len": len(x), "first_diff": fd}
    return {"all_equal": all(c["equal"] for c in cmp.values()) and len(flat(res[a])) == N_EXPECT,
            "equal_rows": sum(c["equal"] for c in cmp.values()), "rows": len(cmp),
            "equal_tokens": sum(c["len"] for c in cmp.values() if c["equal"]), "tokens": sum(c["len"] for c in cmp.values()),
            "diverged_rows": [k for k, c in cmp.items() if not c["equal"]], "detail": cmp}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parent-bin", required=True)
    ap.add_argument("--cand-bin", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    bins = {"A": a.parent_bin, "B": a.cand_bin}
    res, meta, errors = {}, {}, {}
    for n in [REF, *REQUIRED, "A-spec0-exp", "A-df2-exp"]:
        try:
            r = run_leg(n, bins[LEGS[n][0]], a.out)
        except Exception as e:  # noqa: BLE001
            errors[n] = repr(e)[:1500]; print(f"LEG {n} FAILED: {e!r}"[:1500], flush=True); continue
        meta[n] = {k: r.pop(k) for k in list(r) if k.startswith("_")}
        res[n] = r
        print(f"[{time.strftime('%H:%M:%S')}] {n}: {len(keys(r))} rows {len(flat(r))} tok "
              f"sha={hashlib.sha256(','.join(map(str, flat(r))).encode()).hexdigest()[:16]} {meta[n].get('_wall_s')}s "
              f"bgen8_overlap={meta[n].get('_bgen8_overlap')} drafter={meta[n].get('_drafter_lines')[:2]}", flush=True)
    pairs = {}
    for n in REQUIRED:
        if n in res and REF in res:
            pairs[f"{n} vs {REF}"] = compare(res, n, REF)
    for x, y in INFO:
        if x in res and y in res:
            pairs[f"{x} vs {y}"] = compare(res, x, y)
    req_ok = REF in res and len(flat(res[REF])) == N_EXPECT and all(
        f"{n} vs {REF}" in pairs and pairs[f"{n} vs {REF}"]["all_equal"] for n in REQUIRED)
    for n, gate_ref in (("B-df2-exp", "spec_8"), ("B-default-exp", "spec_0")):
        if n in res and REF in res:
            (a.out / f"gate_{n}.json").write_text(json.dumps({"mode": gate_ref, "token_ids": flat(res[n]),
                                                               "reference_token_ids": flat(res[REF])}))
    if REF in res:
        (a.out / "gate_ref_spec0.json").write_text(json.dumps({"mode": "spec_0", "token_ids": flat(res[REF]),
                                                               "reference_token_ids": flat(res[REF])}))
    summary = {"schema": "item278-parity/1", "reference": REF, "required": REQUIRED, "required_pass": req_ok,
               "rows_expected": 19, "tokens_expected": N_EXPECT, "exp": EXP, "legs": {n: LEGS[n][1] for n in LEGS},
               "meta": meta, "errors": errors,
               "sha256": {n: hashlib.sha256(",".join(map(str, flat(r))).encode()).hexdigest() for n, r in res.items()},
               "pairs": pairs}
    (a.out / "parity_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    for p, s in pairs.items():
        print(f"{p}: rows {s['equal_rows']}/{s['rows']} tok {s['equal_tokens']}/{s['tokens']} diverged={s['diverged_rows']}", flush=True)
    print("REQUIRED_PASS" if req_ok else "REQUIRED_FAIL", flush=True)
    return 0 if req_ok else 1


if __name__ == "__main__":
    sys.exit(main())
