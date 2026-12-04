#!/usr/bin/env python3
"""Item #94 Tier-3 Part 2:
  A) Calibrated 32K and 131072-token int8 prefill at c=1 (Baseline 1a4c7f07 vs RC1 4e74c440)
  B) Pinned partial-residency c=64 batched DFlash2 stress on PRO 6000 (expert-cache 4096 / 10240)
     exercising CPU expert work + row-stride path, 2-wave slot reuse (64 + 64 = 128 requests),
     and exact greedy ID parity vs spec-0 oracle.
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""
import contextlib, json, os, pathlib, re, signal, statistics, subprocess as sp, sys, time, urllib.request as http
from datetime import datetime, timezone

OUT = pathlib.Path("/scratch/work/item94-rc1-pro6000/tier3_stress")
OUT.mkdir(parents=True, exist_ok=True)

BIN_BASE = "/scratch/cas/0c1c45f422213eb240bf16b30626ac28389212b28d9f0ee223088031db42c2be/basalt"
BIN_RC1  = "/scratch/cas/72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a/basalt"
REPO_DIR = "/scratch/work/optbot84/src"
MODEL = "/scratch/models/jesdga--Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt"
DFLASH2 = "/data/hf/RadixArk--Qwen4-35B-A3B-Dflash2"
PROFILE = "/scratch/work/optbot84/src/data/profiles/qwen4exp-40x256.prof"
FIXTURES = pathlib.Path("/scratch/work/lane1-pro6000/fixtures")
VENV_PY = "/scratch/ocr-6000-venv/bin/python"
SPEED_RECEIPT = "/scratch/work/item94-rc1-pro6000/speed_receipt_rc1.py"

EXP_FIXED = "a3b_down_stream_min=65,df2_max_t=8"
PORT = 18495
URL = f"http://127.0.0.1:{PORT}/v1"
ALIAS = "jesdga--Qwen4-35B-A3B-Basalt"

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

def parse_gpu_csv(path):
    used, free, temp, clk, pwr, plim = [], [], [], [], [], []
    for line in path.read_text().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 7:
            continue
        try:
            used.append(float(parts[1]))
            free.append(float(parts[2]))
            temp.append(float(parts[3]))
            clk.append(float(parts[4]))
            pwr.append(float(parts[5]))
            plim.append(float(parts[6]))
        except ValueError:
            pass
    return {
        "peak_vram_mib": round(max(used), 1) if used else None,
        "min_free_vram_mib": round(min(free), 1) if free else None,
        "max_temp_c": round(max(temp), 1) if temp else None,
        "median_sm_mhz": round(statistics.median(clk), 1) if clk else None,
        "max_power_w": round(max(pwr), 1) if pwr else None,
        "power_limit_w": round(statistics.median(plim), 1) if plim else None,
    }

@contextlib.contextmanager
def serve_longctx(arm_name, bin_path):
    wait_gpu_idle()
    cmd = [
        VENV_PY, "-m", "serve.server",
        "--engine-bin", bin_path,
        "--model", MODEL,
        "--alias", ALIAS,
        "--port", str(PORT),
        "--max-running", "1",
        "--spec", "8",
        "--dflash2", DFLASH2,
        "--max-context", "135168",
        "--kv", "int8",
        "--ple-io", "direct",
        "--expert-cache", "10240",
        "--expert-profile", PROFILE,
        "--resident-experts",
        "--adapt-swaps", "0",
        "--peer-adapt-swaps", "0",
        "--prompt-cache", "0",
        "--answer-room", "0",
        "--suffix-draft", "0",
        "--ram-reserve-mib", "4096",
        "--vram-reserve-mib", "6200",
        "--pool-workers", "4",
        "--prefill-cpu-share", "0",
        "--decode-timing",
        "--exp", EXP_FIXED,
    ]
    srv_log = OUT / f"{arm_name}.server.log"
    gpu_csv = OUT / f"{arm_name}.gpu.csv"
    with srv_log.open("w") as sf, gpu_csv.open("w") as gf:
        mon = sp.Popen(
            ["nvidia-smi", "-i", "0",
             "--query-gpu=timestamp,memory.used,memory.free,temperature.gpu,clocks.sm,power.draw,power.limit",
             "--format=csv,noheader,nounits", "-lms", "500"],
            stdout=gf, env=ENV
        )
        proc = sp.Popen(cmd, cwd=REPO_DIR, env=ENV, stdout=sf, stderr=sp.STDOUT, start_new_session=True)
        try:
            ready = False
            for _ in range(180):
                if proc.poll() is not None:
                    raise RuntimeError(f"Server {arm_name} exited early:\n" + srv_log.read_text()[-2000:])
                try:
                    with http.urlopen(URL + "/models", timeout=2) as r:
                        r.read()
                    txt = srv_log.read_text()
                    if "weights  loaded" in txt or "listening on" in txt.lower() or "ready" in txt.lower():
                        ready = True
                        break
                except OSError:
                    pass
                time.sleep(1)
            if not ready:
                raise RuntimeError(f"Server {arm_name} startup timeout")
            time.sleep(1.5)
            yield srv_log, gpu_csv
        finally:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=15)
            except sp.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
            mon.terminate()
            try:
                mon.wait(timeout=5)
            except sp.TimeoutExpired:
                mon.kill()
                mon.wait()
            wait_gpu_idle()

def run_longctx_arm(arm_name, bin_path, engine_label):
    out_json = OUT / f"{arm_name}.receipt.json"
    gpu_json = OUT / f"{arm_name}.gpu.json"
    if out_json.exists() and gpu_json.exists():
        print(f"  [cached] {arm_name}", flush=True)
        return json.loads(out_json.read_text()), json.loads(gpu_json.read_text())
    print(f"=== Running calibrated 32K & 131072 prefill: {arm_name} ===", flush=True)
    t0 = time.time()
    with serve_longctx(arm_name, bin_path) as (srv_log, gpu_csv):
        cmd = [
            VENV_PY, SPEED_RECEIPT,
            "--base-url", URL,
            "--model", ALIAS,
            "--engine", engine_label,
            "--quant", "nvfp4",
            "--card", "rtxpro6000",
            "--drafter", "dflash2",
            "--contexts", "32768,131072",
            "--concurrency", "1",
            "--workloads", "code,prose",
            "--reps", "2",
            "--max-tokens", "128",
            "--temperature", "0",
            "--calibrate-prompts",
            "--nonce-seed", "rc1-longctx-v1",
            "--out", str(out_json),
        ]
        sp.run(cmd, check=True, env=ENV)
    gpu_stats = parse_gpu_csv(gpu_csv)
    gpu_json.write_text(json.dumps(gpu_stats, indent=2))
    print(f"  [done] {arm_name} in {time.time()-t0:.1f}s | peak_vram={gpu_stats['peak_vram_mib']} MiB | min_free={gpu_stats['min_free_vram_mib']} MiB", flush=True)
    return json.loads(out_json.read_text()), gpu_stats

def run_c64_partial(tag, bin_path, extra_args, expert_cache=4096, gen_tokens=32):
    cell_dir = OUT / f"c64_partial_{tag}"
    rows_path = cell_dir / "rows.json"
    meta_path = cell_dir / "meta.json"
    if rows_path.exists() and meta_path.exists():
        print(f"  [cached] c64_partial_{tag}", flush=True)
        return json.loads(rows_path.read_text()), json.loads(meta_path.read_text())
    wait_gpu_idle()
    cell_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        bin_path, "--serve", "--model", MODEL,
        "--max-context", "2048",
        "--max-running", "64",
        "--kv", "int8", "--ple-io", "direct",
        "--expert-cache", str(expert_cache), "--expert-profile", PROFILE,
        "--resident-experts", "--mmap-experts",
        "--adapt-swaps", "0", "--peer-adapt-swaps", "0",
        "--prompt-cache", "0", "--suffix-draft", "0",
        "--ram-reserve-mib", "4096", "--vram-reserve-mib", "6200",
        "--pool-workers", "8", "--prefill-cpu-share", "0",
        "--checkpoint-pool-mib", "0", "--eos-ids", "2147483647",
        "--decode-timing", "--deterministic-parity",
        "--exp", EXP_FIXED,
    ] + extra_args
    (cell_dir / "cmd.json").write_text(json.dumps(cmd, indent=2))
    t0 = time.time()
    gpu_csv = cell_dir / "gpu.csv"
    gf = gpu_csv.open("w")
    mon = sp.Popen(
        ["nvidia-smi", "-i", "0",
         "--query-gpu=timestamp,memory.used,memory.free,temperature.gpu,clocks.sm,power.draw,power.limit",
         "--format=csv,noheader,nounits", "-lms", "500"],
        stdout=gf, env=ENV
    )
    proc = sp.Popen(cmd, stdin=sp.PIPE, stdout=sp.PIPE, stderr=(cell_dir / "engine.log").open("w"), bufsize=1, text=True, env=ENV)
    wire = (cell_dir / "wire.log").open("w", buffering=1)
    def rline():
        s = proc.stdout.readline()
        if not s:
            err = (cell_dir / "engine.log").read_text()[-1500:]
            raise RuntimeError(f"engine exit {proc.poll()} in c64_partial_{tag}:\n{err}")
        wire.write(s)
        if s.startswith(("ERR", "BWAIT")):
            raise RuntimeError(f"c64_partial_{tag}: {s.strip()}")
        return s.strip().split()
    def send(s):
        proc.stdin.write(s + "\n")
        proc.stdin.flush()

    base_names = ["conv", "struct", "prose", "code"]
    fixture_txts = {n: (FIXTURES / f"{n}.ids").read_text().strip() for n in base_names}
    waves = {}
    try:
        while rline()[:1] != ["READY"]:
            pass
        for wave_idx in range(2):
            wkey = f"wave{wave_idx}"
            print(f"  [c64_partial_{tag}] submitting {wkey} (64 concurrent slots)...", flush=True)
            for slot in range(64):
                fname = base_names[slot % 4]
                hold = " more=1" if slot < 63 else ""
                send(f"BGEN {slot} {gen_tokens} temperature=0 seed=42{hold} {fixture_txts[fname]}")
            wrows = {str(slot): {"fixture": base_names[slot % 4], "ids": []} for slot in range(64)}
            finished = set()
            first = []
            while len(finished) < 64:
                t = rline()
                if t[:1] == ["T"]:
                    first.extend(map(int, t[1:]))
                if t[:1] == ["BADM"]:
                    wrows[t[1]]["ids"].extend(first)
                    first = []
                if t[:1] == ["BT"]:
                    wrows[t[1]]["ids"] += list(map(int, t[2:]))
                if t[:1] == ["BDONE"]:
                    sidx = t[1]
                    finished.add(int(sidx))
                    wrows[sidx]["done"] = t
                    assert len(wrows[sidx]["ids"]) == int(t[2]) and int(t[2]) > 0, t
            waves[wkey] = wrows
            print(f"  [c64_partial_{tag}] {wkey} finished 64/64 slots!", flush=True)
        send("QUIT")
        try:
            proc.wait(timeout=15)
        except sp.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        wire.close()
        mon.terminate()
        try:
            mon.wait(timeout=5)
        except sp.TimeoutExpired:
            mon.kill()
            mon.wait()
        gf.close()
        wait_gpu_idle()

    log_txt = (cell_dir / "engine.log").read_text()
    wire_txt = (cell_dir / "wire.log").read_text()
    gpu_stats = parse_gpu_csv(gpu_csv)
    round_groups = re.findall(r"basalt batch: round groups:\s*(.+)", log_txt)
    draft_matches = re.findall(r"drafts accepted (\d+) of (\d+)", log_txt)
    prefilled = re.findall(r"pre-filled (\d+) of (\d+) slots", log_txt)
    cpu_pool_lines = [l for l in log_txt.splitlines() if ("cpu" in l.lower() or "miss" in l.lower() or "timing" in l.lower() or "resident" in l.lower())]
    bt_slots = [int(x) for x in re.findall(r"^BT (\d+) ", wire_txt, re.M)]
    running_vals = [int(x) for x in re.findall(r"INFO running=(\d+)", wire_txt)]
    meta = {
        "wall_s": round(time.time() - t0, 2),
        "expert_cache_slots": expert_cache,
        "expert_prefilled": list(prefilled[0]) if prefilled else None,
        "round_groups": round_groups,
        "drafts_accepted_total": sum(int(a) for a, _ in draft_matches),
        "drafts_proposed_total": sum(int(b) for _, b in draft_matches),
        "unique_bt_slots": len(set(bt_slots)),
        "max_running_observed": max(running_vals) if running_vals else 0,
        "gpu": gpu_stats,
        "cpu_evidence_lines": cpu_pool_lines[:15],
    }
    rows_path.write_text(json.dumps(waves))
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"  [done] c64_partial_{tag} in {meta['wall_s']}s | prefilled={meta['expert_prefilled']} | drafts={meta['drafts_accepted_total']}/{meta['drafts_proposed_total']} | max_run={meta['max_running_observed']} | groups={len(round_groups)}", flush=True)
    return waves, meta

def cmp_waves(ref_w, cand_w):
    total = matched = 0
    mismatches = []
    for slot in range(64):
        s = str(slot)
        r, c = ref_w[s]["ids"], cand_w[s]["ids"]
        n = min(len(r), len(c))
        fd = next((i for i in range(n) if r[i] != c[i]), None)
        m = n if fd is None else fd
        total += len(r)
        matched += m
        if fd is not None or len(r) != len(c):
            mismatches.append({"slot": slot, "first_diff": fd, "ref_len": len(r), "cand_len": len(c)})
    return {"matched": matched, "total": total, "exact": matched == total and not mismatches, "mismatches": mismatches[:5]}

def main():
    # Part A: Calibrated 32K and 131072 prefill
    long_base, gpu_base = run_longctx_arm("longctx_base_1a4c", BIN_BASE, "basalt-1a4c7f07-df2-t8")
    long_rc1,  gpu_rc1  = run_longctx_arm("longctx_rc1_4e74",  BIN_RC1,  "basalt-4e74c440-df2-t8")

    # Part B: Pinned partial-residency c=64 batched DFlash2 stress + slot reuse + exact greedy parity
    print("=== Running Pinned Partial-Residency c=64 Batched DFlash2 Stress (expert-cache=4096) ===", flush=True)
    w_s0, m_s0   = run_c64_partial("rc1_s0", BIN_RC1, ["--spec", "0"], expert_cache=4096, gen_tokens=32)
    w_df2, m_df2 = run_c64_partial("rc1_df2", BIN_RC1, ["--spec", "8", "--dflash2", DFLASH2], expert_cache=4096, gen_tokens=32)

    cmp_w0 = cmp_waves(w_s0["wave0"], w_df2["wave0"])
    cmp_w1 = cmp_waves(w_s0["wave1"], w_df2["wave1"])
    cmp_reuse_s0  = cmp_waves(w_s0["wave0"], w_s0["wave1"])
    cmp_reuse_df2 = cmp_waves(w_df2["wave0"], w_df2["wave1"])

    c64_ok = (
        cmp_w0["exact"] and cmp_w1["exact"] and cmp_reuse_s0["exact"] and cmp_reuse_df2["exact"]
        and m_df2["drafts_proposed_total"] > 0
        and m_df2["unique_bt_slots"] == 64
    )

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "longctx_base_1a4c": {"cells": long_base["cells"], "gpu": gpu_base},
        "longctx_rc1_4e74":  {"cells": long_rc1["cells"],  "gpu": gpu_rc1},
        "c64_partial_residency": {
            "expert_cache_slots": 4096,
            "total_model_experts": 10240,
            "cpu_resident_experts": 6144,
            "rc1_s0_meta": m_s0,
            "rc1_df2_meta": m_df2,
            "wave0_df2_vs_s0": cmp_w0,
            "wave1_df2_vs_s0": cmp_w1,
            "slot_reuse_s0_w1_vs_w0": cmp_reuse_s0,
            "slot_reuse_df2_w1_vs_w0": cmp_reuse_df2,
            "all_passed": c64_ok,
        },
    }
    (OUT / "stress_summary.json").write_text(json.dumps(summary, indent=2))
    print("=== STRESS SUMMARY ===", flush=True)
    print(f"c=64 partial-residency: w0_df2_vs_s0={cmp_w0['matched']}/{cmp_w0['total']}, w1_df2_vs_s0={cmp_w1['matched']}/{cmp_w1['total']}, reuse_s0={cmp_reuse_s0['matched']}/{cmp_reuse_s0['total']}, reuse_df2={cmp_reuse_df2['matched']}/{cmp_reuse_df2['total']}, drafts={m_df2['drafts_accepted_total']}/{m_df2['drafts_proposed_total']}, passed={c64_ok}", flush=True)
    if not c64_ok:
        print("C64 PARTIAL-RESIDENCY CHECK FAILED!", flush=True)
        sys.exit(1)
    print("ALL TIER-3 STRESS CHECKS PASSED!", flush=True)

if __name__ == "__main__":
    main()
