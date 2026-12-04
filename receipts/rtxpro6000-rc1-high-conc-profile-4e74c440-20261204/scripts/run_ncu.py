#!/usr/bin/env python3
"""Targeted Nsight Compute (ncu) capture of top c=64 decode kernels on PRO 6000 (sm_120).
Uses --graph-profiling node, interactive BGEN wire driver, and --log-file CSV.
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""
import csv, io, json, os, pathlib, subprocess as sp, time

OUT = pathlib.Path("/scratch/work/item102-pro6000-high-conc-profile/ncu")
OUT.mkdir(parents=True, exist_ok=True)

NCU = "/opt/nvidia/nsight-compute/2025.4.1/ncu"
BIN_RC1 = "/scratch/cas/72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a/basalt"
MODEL = "/scratch/models/jesdga--Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt"
PROFILE = "/scratch/work/optbot84/src/data/profiles/qwen4exp-40x256.prof"
FIXTURES = pathlib.Path("/scratch/work/lane1-pro6000/fixtures")
EXP_FIXED = "a3b_down_stream_min=65,df2_max_t=8"

METRICS = ",".join([
    "gpu__time_duration.sum",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__bytes.sum",
    "lts__t_sector_hit_rate.pct",
    "l1tex__t_sector_hit_rate.pct",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "launch__registers_per_thread",
    "launch__shared_mem_per_block_allocated",
    "launch__grid_size",
    "launch__block_size",
])

TARGETS = [
    ("hc_fused", "hc_fused_kernel", 40, 2),
    ("gdn_rec", "rec_split_seg_kernel", 10, 2),
    ("lm_head_q80", "native_q80_mma_kernel", 2, 2),
    ("moe_gu", "native_gu_stream_kernel", 10, 2),
    ("swiglu_q8", "swiglu_q8_1_entries_pdl_kernel", 10, 2),
    ("dense_tc_one", "dense_tc_one_kernel", 40, 2),
]

def wait_gpu_idle():
    for _ in range(60):
        out = sp.check_output(
            ["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            text=True
        ).strip()
        if not out:
            return
        time.sleep(0.5)

def run_one(tag, regex, skip, count):
    wait_gpu_idle()
    csv_file = OUT / f"{tag}.ncu.csv"
    err_file = OUT / f"{tag}.stderr.txt"
    if csv_file.exists():
        csv_file.unlink()

    cmd = [
        "sudo", "env",
        "CUDA_DEVICE_ORDER=PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES=0",
        NCU,
        "--graph-profiling", "node",
        "--target-processes", "all",
        "--kernel-name-base", "demangled",
        "--kernel-name", f"regex:{regex}",
        "--launch-skip", str(skip),
        "--launch-count", str(count),
        "--metrics", METRICS,
        "--csv",
        "--log-file", str(csv_file),
        BIN_RC1, "--serve",
        "--model", MODEL,
        "--max-running", "64",
        "--max-context", "4096",
        "--kv", "int8",
        "--ple-io", "direct",
        "--expert-cache", "10240",
        "--expert-profile", PROFILE,
        "--resident-experts",
        "--adapt-swaps", "0",
        "--peer-adapt-swaps", "0",
        "--prompt-cache", "0",
        "--suffix-draft", "0",
        "--ram-reserve-mib", "4096",
        "--vram-reserve-mib", "6200",
        "--pool-workers", "4",
        "--prefill-cpu-share", "0",
        "--spec", "0",
        "--exp", EXP_FIXED,
    ]
    print(f"=== [ncu] Profiling {tag} (regex={regex}, skip={skip}, count={count}) ===", flush=True)
    t0 = time.time()
    fnames = ["conv", "struct", "prose", "code"]
    ftxt = [(FIXTURES / f"{n}.ids").read_text().strip() for n in fnames]

    proc = sp.Popen(cmd, stdin=sp.PIPE, stdout=sp.PIPE, stderr=err_file.open("w"), bufsize=1, text=True)
    try:
        while True:
            line = proc.stdout.readline()
            if not line:
                break
            if line.startswith("READY "):
                break
        for slot in range(64):
            hold = " more=1" if slot < 63 else ""
            proc.stdin.write(f"BGEN {slot} 3 temperature=0 seed=42{hold} {ftxt[slot % 4]}\n")
        proc.stdin.flush()
        done = 0
        while done < 64:
            line = proc.stdout.readline()
            if not line:
                break
            if line.startswith("BDONE "):
                done += 1
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.wait(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        wait_gpu_idle()

    parsed = []
    if csv_file.exists():
        txt = csv_file.read_text(errors="replace")
        csv_lines = [l for l in txt.splitlines() if l.startswith('"ID"') or (l.startswith('"') and '","' in l)]
        if csv_lines:
            reader = csv.DictReader(io.StringIO("\n".join(csv_lines)))
            by_id = {}
            for row in reader:
                rid = row.get("ID", "0")
                kname = row.get("Kernel Name", "")
                mname = row.get("Metric Name", "")
                mval = row.get("Metric Value", "")
                munit = row.get("Metric Unit", "")
                by_id.setdefault(rid, {"kernel": kname, "metrics": {}})
                by_id[rid]["metrics"][mname] = f"{mval} {munit}".strip()
            parsed = list(by_id.values())

    print(f"  [{tag}] rc={proc.returncode} in {time.time()-t0:.1f}s | kernels_captured={len(parsed)}", flush=True)
    for item in parsed[:1]:
        m = item["metrics"]
        print(
            f"    {item['kernel'][:72]}\n"
            f"    dur={m.get('gpu__time_duration.sum')} | SM={m.get('sm__throughput.avg.pct_of_peak_sustained_elapsed')} | "
            f"DRAM={m.get('dram__throughput.avg.pct_of_peak_sustained_elapsed')} ({m.get('dram__bytes.sum')}) | "
            f"L2_hit={m.get('lts__t_sector_hit_rate.pct')} | L1_hit={m.get('l1tex__t_sector_hit_rate.pct')} | "
            f"occ={m.get('sm__warps_active.avg.pct_of_peak_sustained_active')} | "
            f"regs={m.get('launch__registers_per_thread')} | smem={m.get('launch__shared_mem_per_block_allocated')} | "
            f"grid={m.get('launch__grid_size')} blk={m.get('launch__block_size')}",
            flush=True
        )
    return {"tag": tag, "rc": proc.returncode, "kernels": parsed}

def main():
    res = {}
    for tag, regex, skip, count in TARGETS:
        res[tag] = run_one(tag, regex, skip, count)
        (OUT / "ncu_summary.json").write_text(json.dumps(res, indent=2))
    print("\nALL NCU DONE ->", OUT / "ncu_summary.json")

if __name__ == "__main__":
    main()
