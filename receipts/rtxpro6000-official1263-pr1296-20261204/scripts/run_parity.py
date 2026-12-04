#!/usr/bin/env python3
"""Item #42 Step 1: Exact 1024-ID greedy token-ID parity on official jesdga/Qwen4-35B-A3B-Basalt #1263 pack.
Compares 40b560297b and cafda9ea (spec=0, dflash2 hc_mean, dflash2 hc_block_input, mtp) vs upstream af7153c7 spec=0.
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""
import json, os, pathlib, subprocess as sp, sys, time

OUT = pathlib.Path("/scratch/work/item42-official1263-pack/parity")
OUT.mkdir(parents=True, exist_ok=True)

BIN_AF71 = "/scratch/work/basalt-1263-rebase/base-af7153c7/bin/basalt"
BIN_40B5 = "/scratch/work/basalt-1263-rebase/repo/bin/basalt"
BIN_CAFD = "/scratch/cas/6d05daaaea2678cffb1ac85007129c6f8f1bea103e5b27f7b0c736b3b17a47ff/basalt"

MODEL = "/scratch/models/jesdga--Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt"
DFLASH2 = "/data/hf/RadixArk--Qwen4-35B-A3B-Dflash2"
PROFILE = "/scratch/work/basalt-1263-pr1296/repo/data/profiles/qwen4exp-40x256.prof"
FIXTURES = pathlib.Path("/scratch/work/lane1-pro6000/fixtures")

ENV = os.environ.copy()
ENV["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
ENV["CUDA_VISIBLE_DEVICES"] = "0"

def wait_gpu_idle():
    for _ in range(120):
        out = sp.check_output(
            ["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            text=True, env=ENV
        ).strip()
        if not out:
            return
        time.sleep(0.5)
    raise RuntimeError(f"GPU 0 busy: {out}")

def run_cell(tag, bin_path, extra_args, kind):
    cell_dir = OUT / f"{tag}-{kind}"
    rows_path = cell_dir / "rows.json"
    if rows_path.exists():
        print(f"  [cached] {tag}-{kind}", flush=True)
        return json.loads(rows_path.read_text())
    wait_gpu_idle()
    cell_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        bin_path, "--serve", "--model", MODEL,
        "--max-context", "8448",
        "--kv", "int8", "--ple-io", "direct",
        "--expert-cache", "10240", "--expert-profile", PROFILE,
        "--resident-experts", "--adapt-swaps", "0", "--peer-adapt-swaps", "0",
        "--prompt-cache", "0", "--ram-reserve-mib", "4096", "--vram-reserve-mib", "6200",
        "--pool-workers", "4", "--prefill-cpu-share", "0",
        "--max-running", "8", "--checkpoint-pool-mib", "0", "--eos-ids", "2147483647",
    ] + extra_args
    (cell_dir / "cmd.json").write_text(json.dumps(cmd, indent=2))
    t0 = time.time()
    proc = sp.Popen(cmd, stdin=sp.PIPE, stdout=sp.PIPE, stderr=(cell_dir / "engine.log").open("w"), bufsize=1, text=True, env=ENV)
    wire = (cell_dir / "wire.log").open("w", buffering=1)
    def rline():
        s = proc.stdout.readline()
        if not s:
            err = (cell_dir / "engine.log").read_text()[-1500:]
            raise RuntimeError(f"engine exit {proc.poll()} in {tag}-{kind}:\n{err}")
        wire.write(s)
        if s.startswith(("ERR", "BWAIT")):
            raise RuntimeError(f"{tag}-{kind}: {s.strip()}")
        return s.strip().split()
    def send(s):
        proc.stdin.write(s + "\n")
        proc.stdin.flush()
    names = ["conv", "struct", "prose", "code"]
    try:
        while rline()[:1] != ["READY"]:
            pass
        rows = {}
        if kind == "short":
            for name in names:
                ids_txt = (FIXTURES / f"{name}.ids").read_text().strip()
                send(f"GEN 128 temperature=0 seed=42 {ids_txt}")
                ids = []
                while True:
                    t = rline()
                    if t[:1] == ["T"]:
                        ids += list(map(int, t[1:]))
                    if t[:1] == ["DONE"]:
                        assert len(ids) == int(t[1]) and ids, t
                        rows[name] = {"ids": ids, "done": t}
                        break
        else:
            for i, name in enumerate(names):
                ids_txt = (FIXTURES / f"{name}.ids").read_text().strip()
                hold = " more=1" if i < 3 else ""
                send(f"BGEN {i} 128 temperature=0 seed=42{hold} {ids_txt}")
            rows = {n: {"ids": []} for n in names}
            finished = set()
            first = []
            while len(finished) < 4:
                t = rline()
                if t[:1] == ["T"]:
                    first.extend(map(int, t[1:]))
                if t[:1] == ["BADM"]:
                    rows[names[int(t[1])]]["ids"].extend(first)
                    first = []
                if t[:1] == ["BT"]:
                    rows[names[int(t[1])]]["ids"] += list(map(int, t[2:]))
                if t[:1] == ["BDONE"]:
                    idx = int(t[1])
                    finished.add(idx)
                    rows[names[idx]]["done"] = t
                    assert len(rows[names[idx]]["ids"]) == int(t[2]) and int(t[2]) > 0, t
        rows_path.write_text(json.dumps(rows))
        print(f"  [done] {tag}-{kind} in {time.time()-t0:.1f}s", flush=True)
        return rows
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except sp.TimeoutExpired:
            proc.kill()
            proc.wait()
        wire.close()
        wait_gpu_idle()

def compare_1024(ref_s, ref_b, cand_s, cand_b):
    total = matched = 0
    details = {}
    for kind, ref, cand in [("short", ref_s, cand_s), ("batch", ref_b, cand_b)]:
        for name in ["conv", "struct", "prose", "code"]:
            r, c = ref[name]["ids"], cand[name]["ids"]
            n = min(len(r), len(c))
            fd = next((i for i in range(n) if r[i] != c[i]), None)
            m = n if fd is None else fd
            total += len(r)
            matched += m
            details[f"{kind}/{name}"] = {"matched_prefix": m, "total": len(r), "first_diff": fd}
    return {"matched": matched, "total": total, "exact": matched == total, "details": details}

def main():
    configs = [
        ("af7153c7_s0", BIN_AF71, ["--spec", "0"]),
        ("40b56029_s0", BIN_40B5, ["--spec", "0"]),
        ("cafda9ea_s0", BIN_CAFD, ["--spec", "0"]),
        ("cafda9ea_df2_hc_mean", BIN_CAFD, ["--spec", "8", "--dflash2", DFLASH2, "--dflash2-features", "hc_mean", "--exp", "df2_max_t=40"]),
        ("cafda9ea_df2_hc_block_input", BIN_CAFD, ["--spec", "8", "--dflash2", DFLASH2, "--dflash2-features", "hc_block_input", "--exp", "df2_max_t=40"]),
        ("cafda9ea_mtp", BIN_CAFD, ["--spec", "8", "--drafter", "mtp"]),
    ]
    res = {}
    for tag, bpath, args in configs:
        print(f"=== Running {tag} ===", flush=True)
        res[tag] = {
            "short": run_cell(tag, bpath, args, "short"),
            "batch": run_cell(tag, bpath, args, "batch"),
        }
    ref_s, ref_b = res["af7153c7_s0"]["short"], res["af7153c7_s0"]["batch"]
    summary = {}
    for tag, _, _ in configs[1:]:
        cmp = compare_1024(ref_s, ref_b, res[tag]["short"], res[tag]["batch"])
        summary[f"{tag}_vs_af7153c7_s0"] = cmp
        print("PARITY", tag, "vs af7153c7_s0:", f"{cmp['matched']}/{cmp['total']}", "exact=", cmp["exact"], flush=True)
    # Also cross-compare hc_block_input vs hc_mean
    summary["cafda9ea_df2_hc_block_input_vs_hc_mean"] = compare_1024(
        res["cafda9ea_df2_hc_mean"]["short"], res["cafda9ea_df2_hc_mean"]["batch"],
        res["cafda9ea_df2_hc_block_input"]["short"], res["cafda9ea_df2_hc_block_input"]["batch"],
    )
    (OUT / "parity_summary.json").write_text(json.dumps(summary, indent=2))
    print("ALL PARITY CHECKS COMPLETE", flush=True)

if __name__ == "__main__":
    main()
