#!/usr/bin/env python3
"""Item #130 (optbot114): Cold OFF/ON/ON/OFF ABBA (c=1,8,16,32,64 at 8K) + separate c=64 nsys trace.
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sqlite3
import statistics
import subprocess
import threading
import time

ROOT = Path("/scratch/work/item130-optbot114-df2-skip-zero-spare")
ABBA_OUT = ROOT / "abba"
NSYS_OUT = ROOT / "nsys"
NSYS = "/opt/nvidia/nsight-systems/2025.5.2/bin/nsys"

CAND = "/scratch/cas/a3a236670e47c6bfd4991a27a29e6f045b01cd3cf9b98a21b4cc1fc75e98dc85/basalt"
CAND_SHA = "a3a236670e47c6bfd4991a27a29e6f045b01cd3cf9b98a21b4cc1fc75e98dc85"
MODEL = "/scratch/models/jesdga--Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt"
DFLASH2 = "/data/hf/RadixArk--Qwen4-35B-A3B-Dflash2"
PROFILE = "/scratch/work/optbot84/src/data/profiles/qwen4exp-40x256.prof"
FIXTURES = Path("/scratch/work/lane1-pro6000/fixtures")

ENV = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0")
CTX = 8192
GEN = 128
WORKLOADS = ("code", "prose", "structured")
CONCURRENCIES = (1, 8, 16, 32, 64)
ARMS = (
    ("A1", 0),
    ("B1", 1),
    ("B2", 1),
    ("A2", 0),
)
BUILD_PROCS = {"nvcc", "ptxas", "cicc", "cc1plus", "nvlink", "gcc", "g++", "clang", "clang++"}

def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")

def wait_gpu_idle():
    for _ in range(120):
        out = subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            text=True, env=ENV,
        ).strip()
        if not out:
            return
        time.sleep(0.5)
    raise RuntimeError(f"GPU 0 busy: {out}")

def check_builds():
    active = subprocess.check_output(["ps", "-eo", "stat=,comm="], text=True)
    return [cmd for line in active.splitlines() for st, cmd in [line.split(maxsplit=1)]
            if st[0] not in "TZ" and cmd in BUILD_PROCS]

def make_panel(c: int):
    spec = [("cold", "code"), ("steady", "code"), ("steady", "prose"), ("steady", "structured")]
    panel = []
    for idx, (phase, wl) in enumerate(spec):
        raw = (FIXTURES / f"{CTX}-{wl}.ids").read_text().strip().split(",")
        assert len(raw) == CTX, f"Fixture {wl} len {len(raw)} != {CTX}"
        prompts = []
        for slot in range(c):
            p = list(raw)
            nonce = f"item130-abba:c{c}:s{idx}:{wl}:slot{slot}"
            p[20] = str(1000 + int(hashlib.sha256(nonce.encode()).hexdigest()[:8], 16) % 50000)
            p[21] = str(1000 + idx * 100 + slot)
            prompts.append(",".join(p))
        panel.append((idx, phase, wl, prompts))
    return panel

def run_sample(proc, read, prompts, nout):
    c = len(prompts)
    admitted = set()
    done = set()
    tok_counts = defaultdict(int)
    prompt_lens = []
    drafts_accepted = 0
    drafts_offered = 0

    all_admitted_ns = None
    first_bdone_ns = None
    win_times = []
    win_tokens = []
    cur_win_toks = 0
    cur_win_slots = set()
    pending_first = 0

    if c == 1:
        proc.stdin.write(f"GEN {nout} temperature=0 seed=42 {prompts[0]}\n")
    else:
        for i, p in enumerate(prompts):
            more = " more=1" if i + 1 < c else ""
            proc.stdin.write(f"BGEN {i} {nout} temperature=0 seed=42{more} {p}\n")
    proc.stdin.flush()

    while len(done) < c:
        row, ts = read()
        if not row:
            continue
        head, *fields = row
        if head == "T":
            n = len(fields)
            if c == 1:
                tok_counts[0] += n
                if tok_counts[0] > n:
                    win_times.append(ts)
                    win_tokens.append(n)
                else:
                    all_admitted_ns = ts
            else:
                pending_first += n
        elif head == "BADM":
            slot = int(fields[0])
            tok_counts[slot] += pending_first
            pending_first = 0
            admitted.add(slot)
            if len(admitted) == c and all_admitted_ns is None:
                all_admitted_ns = ts
        elif head == "BT":
            slot = int(fields[0])
            n = len(fields) - 1
            tok_counts[slot] += n
            if all_admitted_ns is not None and first_bdone_ns is None:
                cur_win_toks += n
                cur_win_slots.add(slot)
                if len(cur_win_slots) == c:
                    win_times.append(ts)
                    win_tokens.append(cur_win_toks)
                    cur_win_toks = 0
                    cur_win_slots.clear()
        elif head == "BDONE":
            slot, length = int(fields[0]), int(fields[1])
            assert length == nout, f"Short BDONE slot {slot}: {length}/{nout}"
            if first_bdone_ns is None:
                first_bdone_ns = ts
            done.add(slot)
        elif head == "DONE":
            prompt_lens.append(int(fields[1]))
            if len(fields) >= 7:
                drafts_accepted += int(fields[5])
                drafts_offered += int(fields[6])
            if c == 1:
                assert int(fields[0]) == nout, f"Short solo DONE: {fields[0]}/{nout}"
                done.add(0)

    assert len(prompt_lens) == c and all(pl == CTX for pl in prompt_lens), f"Bad prompt lens: {prompt_lens[:5]}"
    assert c == 1 or len(admitted) == c, f"Admitted {len(admitted)}/{c}"
    assert all(tok_counts[i] == nout for i in range(c)), "Token count mismatch"
    assert len(win_times) >= 4, f"Too few overlap windows: {len(win_times)}"

    n_wins = len(win_times) - 1
    wall_s = (win_times[-1] - win_times[0]) / 1e9
    emitted_tokens = sum(win_tokens[1:])
    agg_tok_s = emitted_tokens / wall_s
    ms_per_win = (wall_s * 1000.0) / n_wins
    passes_per_s = n_wins / wall_s
    dl = emitted_tokens / (c * n_wins)
    return {
        "live_slots": c,
        "overlap_windows": n_wins,
        "overlap_wall_s": round(wall_s, 4),
        "overlap_emitted_tokens": emitted_tokens,
        "aggregate_tok_s": round(agg_tok_s, 2),
        "ms_per_window": round(ms_per_win, 3),
        "passes_per_s": round(passes_per_s, 3),
        "dl": round(dl, 4),
        "kept_rows_total": c * nout,
        "offered_rows_total": drafts_offered,
        "accepted_rows_total": drafts_accepted,
        "target_rows_est": n_wins * c + drafts_offered,
    }

def run_arm(c: int, arm_name: str, skip_flag: int, panel):
    wait_gpu_idle()
    folder = ABBA_OUT / f"c{c}" / arm_name
    folder.mkdir(parents=True, exist_ok=True)
    exp = f"a3b_down_stream_min=65,df2_max_t=40,df2_skip_zero_spare={skip_flag}"
    cmd = [
        CAND, "--serve", "--model", MODEL, "--max-context", "8448",
        "--max-running", str(c), "--kv", "int8", "--ple-io", "direct",
        "--expert-cache", "10240", "--expert-profile", PROFILE, "--resident-experts",
        "--adapt-swaps", "0", "--peer-adapt-swaps", "0", "--prompt-cache", "0",
        "--suffix-draft", "0", "--ram-reserve-mib", "4096", "--vram-reserve-mib", "6200",
        "--checkpoint-pool-mib", "0", "--pool-workers", "4", "--prefill-cpu-share", "0",
        "--eos-ids", "2147483647", "--decode-timing",
        "--spec", "8", "--dflash2", DFLASH2,
        "--exp", exp,
    ]
    write_json(folder / "command.json", cmd)
    gpu_csv = folder / "gpu.csv"
    stop_watch = threading.Event()
    builds_seen = set()

    def watch_builds():
        while not stop_watch.is_set():
            builds_seen.update(check_builds())
            stop_watch.wait(1.0)

    watcher = threading.Thread(target=watch_builds, daemon=True)
    watcher.start()
    gpu_mon = subprocess.Popen(
        ["nvidia-smi", "-i", "0",
         "--query-gpu=timestamp,memory.used,memory.free,temperature.gpu,power.draw,power.limit",
         "--format=csv,noheader,nounits", "-lms", "500"],
        stdout=gpu_csv.open("w"), stderr=subprocess.DEVNULL, text=True, env=ENV,
    )

    samples = []
    t_boot = time.monotonic()
    with (folder / "engine.log").open("w") as stderr, (folder / "wire.log").open("w", buffering=1) as wire:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=stderr, text=True, env=ENV, bufsize=1)
        def read():
            line = proc.stdout.readline()
            ts = time.monotonic_ns()
            if not line or line.startswith(("ERR", "BWAIT")):
                msg = line.strip() or "engine exited"
                raise RuntimeError(f"{folder}: {msg}")
            wire.write(line)
            return line.split(), ts
        try:
            while read()[0][:1] != ["READY"]:
                pass
            load_s = round(time.monotonic() - t_boot, 2)
            for idx, phase, wl, prompts in panel:
                s = run_sample(proc, read, prompts, GEN)
                s["sample_idx"] = idx
                s["phase"] = phase
                s["workload"] = wl
                samples.append(s)
                print(f"  [c={c} {arm_name} skip={skip_flag} #{idx} {phase}/{wl}] "
                      f"agg={s['aggregate_tok_s']:.1f} tok/s | {s['ms_per_window']:.2f} ms/win | "
                      f"passes/s={s['passes_per_s']:.2f} | dl={s['dl']:.3f} | "
                      f"acc/off={s['accepted_rows_total']}/{s['offered_rows_total']}", flush=True)
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            if proc.wait(timeout=60) != 0:
                raise RuntimeError(f"Nonzero exit in {folder}")
        finally:
            stop_watch.set()
            watcher.join()
            gpu_mon.terminate()
            gpu_mon.wait(timeout=15)
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            wait_gpu_idle()

    if builds_seen:
        raise RuntimeError(f"Concurrent build detected during {folder}: {sorted(builds_seen)}")

    facts = (folder / "wire.log").read_text()
    eng = (folder / "engine.log").read_text()
    assert "spill_experts=0 spill_total=10240" in facts, f"Expert spill in {folder}"
    assert "drafter: DFlash 2" in eng, f"DFlash2 not loaded in {folder}"

    req_drafts = [(int(a), int(b)) for a, b in re.findall(r"drafts accepted (\d+) of (\d+)", eng)]
    if len(req_drafts) == len(samples) * c:
        for i, s in enumerate(samples):
            chunk = req_drafts[i * c : (i + 1) * c]
            s["accepted_rows_total"] = sum(a for a, _ in chunk)
            s["offered_rows_total"] = sum(b for _, b in chunk)
            s["target_rows_est"] = s["overlap_windows"] * c + s["offered_rows_total"]

    gpu_rows = [r.split(", ") for r in gpu_csv.read_text().splitlines() if len(r.split(", ")) == 6]
    min_free_vram = min(float(r[2]) for r in gpu_rows) if gpu_rows else None
    peak_used_vram = max(float(r[1]) for r in gpu_rows) if gpu_rows else None
    peak_temp = max(float(r[3]) for r in gpu_rows) if gpu_rows else None
    peak_power = max(float(r[4]) for r in gpu_rows if r[4] != "[N/A]") if gpu_rows else None
    power_limit = max(float(r[5]) for r in gpu_rows if r[5] != "[N/A]") if gpu_rows else None
    widths = sorted(set(map(int, re.findall(r"captured the batch window for (\d+) rows", eng))))
    eff_cap = max(widths) if widths else (8 if c == 1 else c)

    res = {
        "arm": arm_name,
        "df2_skip_zero_spare": skip_flag,
        "load_s": load_s,
        "effective_cap": eff_cap,
        "captured_widths": widths,
        "min_free_vram_mib": min_free_vram,
        "peak_used_vram_mib": peak_used_vram,
        "peak_temp_c": peak_temp,
        "peak_power_w": peak_power,
        "power_limit_w": power_limit,
        "cold_sample": samples[0],
        "steady_samples": samples[1:],
        "steady_median_tok_s": round(statistics.median(s["aggregate_tok_s"] for s in samples[1:]), 2),
        "steady_median_ms_per_window": round(statistics.median(s["ms_per_window"] for s in samples[1:]), 3),
        "steady_median_passes_per_s": round(statistics.median(s["passes_per_s"] for s in samples[1:]), 3),
        "steady_median_dl": round(statistics.median(s["dl"] for s in samples[1:]), 4),
    }
    write_json(folder / "result.json", res)
    return res

def summarize_cell(arms: dict):
    st_med = {a: arms[a]["steady_median_tok_s"] for a in ("A1", "B1", "B2", "A2")}
    st_off_mean = statistics.mean((st_med["A1"], st_med["A2"]))
    st_off_best = max(st_med["A1"], st_med["A2"])
    st_on_mean = statistics.mean((st_med["B1"], st_med["B2"]))
    st_delta_vs_mean = 100.0 * (st_on_mean / st_off_mean - 1.0)
    st_delta_vs_best = 100.0 * (st_on_mean / st_off_best - 1.0)

    cold_tok = {a: arms[a]["cold_sample"]["aggregate_tok_s"] for a in ("A1", "B1", "B2", "A2")}
    cold_off_mean = statistics.mean((cold_tok["A1"], cold_tok["A2"]))
    cold_on_mean = statistics.mean((cold_tok["B1"], cold_tok["B2"]))
    cold_delta_pct = 100.0 * (cold_on_mean / cold_off_mean - 1.0)

    rng = random.Random(130)
    rates = {a: [s["aggregate_tok_s"] for s in arms[a]["steady_samples"]] for a in ("A1", "B1", "B2", "A2")}
    eff = []
    for _ in range(10000):
        idx = rng.choices(range(len(rates["A1"])), k=len(rates["A1"]))
        m = {a: statistics.median(rates[a][i] for i in idx) for a in rates}
        eff.append(100.0 * (statistics.mean((m["B1"], m["B2"])) / statistics.mean((m["A1"], m["A2"])) - 1.0))
    eff.sort()

    return {
        "steady_arm_median_tok_s": st_med,
        "steady_off_mean_tok_s": round(st_off_mean, 2),
        "steady_off_best_tok_s": round(st_off_best, 2),
        "steady_on_mean_tok_s": round(st_on_mean, 2),
        "steady_delta_vs_mean_pct": round(st_delta_vs_mean, 3),
        "steady_delta_vs_best_pct": round(st_delta_vs_best, 3),
        "steady_ci95_vs_mean_pct": [round(eff[250], 3), round(eff[9750], 3)],
        "cold_arm_tok_s": cold_tok,
        "cold_off_mean_tok_s": round(cold_off_mean, 2),
        "cold_on_mean_tok_s": round(cold_on_mean, 2),
        "cold_delta_pct": round(cold_delta_pct, 3),
        "steady_ms_per_window": {a: arms[a]["steady_median_ms_per_window"] for a in ("A1", "B1", "B2", "A2")},
        "steady_passes_per_s": {a: arms[a]["steady_median_passes_per_s"] for a in ("A1", "B1", "B2", "A2")},
        "steady_dl": {a: arms[a]["steady_median_dl"] for a in ("A1", "B1", "B2", "A2")},
        "effective_cap": {a: arms[a]["effective_cap"] for a in ("A1", "B1", "B2", "A2")},
        "min_free_vram_mib": {a: arms[a]["min_free_vram_mib"] for a in ("A1", "B1", "B2", "A2")},
        "power_limit_w": {a: arms[a]["power_limit_w"] for a in ("A1", "B1", "B2", "A2")},
    }

def merge_intervals_ns(intervals):
    if not intervals:
        return 0
    intervals.sort()
    total = 0
    cs, ce = intervals[0]
    for s, e in intervals[1:]:
        if s <= ce:
            if e > ce:
                ce = e
        else:
            total += ce - cs
            cs, ce = s, e
    total += ce - cs
    return total

def run_nsys_c64(tag: str, skip_flag: int):
    wait_gpu_idle()
    cell_dir = NSYS_OUT / tag
    cell_dir.mkdir(parents=True, exist_ok=True)
    rep = cell_dir / f"{tag}.nsys-rep"
    sq = cell_dir / f"{tag}.sqlite"
    eng_log = cell_dir / "engine.log"
    panel = make_panel(64)
    prompts = panel[0][3]
    gen = 48
    exp = f"a3b_down_stream_min=65,df2_max_t=40,df2_skip_zero_spare={skip_flag}"
    cmd = [
        NSYS, "profile", "--trace=cuda,nvtx", "--cuda-graph-trace=node",
        "--force-overwrite=true", "-o", str(cell_dir / tag),
        CAND, "--serve", "--model", MODEL, "--max-context", "8448",
        "--max-running", "64", "--kv", "int8", "--ple-io", "direct",
        "--expert-cache", "10240", "--expert-profile", PROFILE, "--resident-experts",
        "--adapt-swaps", "0", "--peer-adapt-swaps", "0", "--prompt-cache", "0",
        "--suffix-draft", "0", "--ram-reserve-mib", "4096", "--vram-reserve-mib", "6200",
        "--checkpoint-pool-mib", "0", "--pool-workers", "4", "--prefill-cpu-share", "0",
        "--eos-ids", "2147483647", "--decode-timing",
        "--spec", "8", "--dflash2", DFLASH2,
        "--exp", exp,
    ]
    print(f"=== [nsys] Capturing {tag} (c=64, skip={skip_flag}, gen={gen}) ===", flush=True)
    t_proc = time.monotonic_ns()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=eng_log.open("w"), text=True, env=ENV, bufsize=1)
    admitted = 0
    finished = 0
    t_dec_s = None
    t_dec_e = None
    toks_in_win = 0
    try:
        while proc.stdout.readline().strip().split()[:1] != ["READY"]:
            pass
        for slot in range(64):
            more = " more=1" if slot < 63 else ""
            proc.stdin.write(f"BGEN {slot} {gen} temperature=0 seed=42{more} {prompts[slot]}\n")
        proc.stdin.flush()
        while finished < 64:
            t = proc.stdout.readline().strip().split()
            if not t:
                continue
            if t[0] == "BADM":
                admitted += 1
                if admitted == 64:
                    t_dec_s = time.monotonic_ns()
            elif t[0] == "BT":
                if t_dec_s is not None and t_dec_e is None:
                    toks_in_win += len(t) - 2
            elif t[0] == "BDONE":
                if t_dec_e is None:
                    t_dec_e = time.monotonic_ns()
                finished += 1
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.wait(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        wait_gpu_idle()

    subprocess.run([NSYS, "export", "--type=sqlite", "--force-overwrite=true", "-o", str(sq), str(rep)], check=True, env=ENV)
    kern_sum = subprocess.check_output([NSYS, "stats", "--report", "cuda_gpu_kern_sum", "--force-export=true", str(rep)], text=True, env=ENV)
    (cell_dir / "cuda_gpu_kern_sum.txt").write_text(kern_sum)

    win_s = max(0, (t_dec_s - t_proc) + 50_000_000)
    win_e = max(win_s + 1, (t_dec_e - t_proc))
    con = sqlite3.connect(str(sq))
    cur = con.cursor()
    smap = dict(cur.execute("SELECT id, value FROM StringIds").fetchall())
    cols = [r[1] for r in cur.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)").fetchall()]
    ncol = "demangledName" if "demangledName" in cols else "shortName"
    rows = cur.execute(
        f"SELECT start, end, {ncol} FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE end >= ? AND start <= ? ORDER BY start",
        (win_s, win_e)
    ).fetchall()

    df2_kernels = defaultdict(lambda: {"count": 0, "total_ns": 0})
    all_kernels = defaultdict(lambda: {"count": 0, "total_ns": 0})
    all_intervals = []
    df2_intervals = []
    for s, e, nid in rows:
        cs, ce = max(s, win_s), min(e, win_e)
        if ce <= cs:
            continue
        dur = ce - cs
        kname = smap.get(nid, str(nid))
        all_intervals.append((cs, ce))
        all_kernels[kname]["count"] += 1
        all_kernels[kname]["total_ns"] += dur
        nl = kname.lower()
        if any(k in nl for k in ("dflash", "df2", "draft", "scatter_kv", "kv_scatter", "df2_")):
            df2_kernels[kname]["count"] += 1
            df2_kernels[kname]["total_ns"] += dur
            df2_intervals.append((cs, ce))
    con.close()

    wall_ms = (win_e - win_s) / 1e6
    gpu_busy_ms = merge_intervals_ns(all_intervals) / 1e6
    df2_busy_ms = merge_intervals_ns(df2_intervals) / 1e6
    df2_sum_ms = sum(v["total_ns"] for v in df2_kernels.values()) / 1e6
    df2_launches = sum(v["count"] for v in df2_kernels.values())
    top_df2 = sorted(
        [{"kernel": k[:120], "count": v["count"], "total_ms": round(v["total_ns"] / 1e6, 3)} for k, v in df2_kernels.items()],
        key=lambda x: -x["total_ms"]
    )[:15]
    top_all = sorted(
        [{"kernel": k[:120], "count": v["count"], "total_ms": round(v["total_ns"] / 1e6, 3)} for k, v in all_kernels.items()],
        key=lambda x: -x["total_ms"]
    )[:20]

    out = {
        "tag": tag,
        "df2_skip_zero_spare": skip_flag,
        "decode_wall_ms": round(wall_ms, 2),
        "gpu_busy_ms": round(gpu_busy_ms, 2),
        "gpu_gap_ms": round(wall_ms - gpu_busy_ms, 2),
        "gpu_busy_pct": round(100.0 * gpu_busy_ms / wall_ms, 2),
        "tokens_in_window": toks_in_win,
        "window_tok_s": round(toks_in_win / (wall_ms / 1000.0), 2),
        "df2_kernel_launches": df2_launches,
        "df2_kernel_sum_ms": round(df2_sum_ms, 3),
        "df2_kernel_busy_ms": round(df2_busy_ms, 3),
        "df2_top_kernels": top_df2,
        "top20_all_kernels": top_all,
    }
    write_json(cell_dir / "analysis.json", out)
    print(f"  [nsys {tag}] wall={out['decode_wall_ms']}ms | busy={out['gpu_busy_ms']}ms ({out['gpu_busy_pct']}%) | "
          f"gap={out['gpu_gap_ms']}ms | tok/s={out['window_tok_s']} | "
          f"df2_launches={df2_launches} ({out['df2_kernel_sum_ms']}ms)", flush=True)
    return out

def main():
    ABBA_OUT.mkdir(parents=True, exist_ok=True)
    NSYS_OUT.mkdir(parents=True, exist_ok=True)
    summary_path = ABBA_OUT / "summary.json"
    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "gpu": "NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB, sm_120)",
        "commit": "610f2d7ac7502f3d4af810ffb48cbfab1b13a1b5",
        "candidate_sha256": CAND_SHA,
        "context_tokens": CTX,
        "output_tokens": GEN,
        "arms": {"A": "df2_skip_zero_spare=0", "B": "df2_skip_zero_spare=1"},
        "cells": {},
    }

    for c in CONCURRENCIES:
        print(f"\n=== ABBA c={c} (8K, A1/B1/B2/A2) ===", flush=True)
        panel = make_panel(c)
        arms = {}
        for arm_name, skip_flag in ARMS:
            arms[arm_name] = run_arm(c, arm_name, skip_flag, panel)
        cell_sum = summarize_cell(arms)
        summary["cells"][f"c{c}"] = cell_sum
        write_json(summary_path, summary)
        print(f"==> [SUMMARY c={c}] steady: OFF={cell_sum['steady_off_mean_tok_s']} -> ON={cell_sum['steady_on_mean_tok_s']} tok/s "
              f"({cell_sum['steady_delta_vs_mean_pct']:+.2f}%, CI95={cell_sum['steady_ci95_vs_mean_pct']}); "
              f"cold: OFF={cell_sum['cold_off_mean_tok_s']} -> ON={cell_sum['cold_on_mean_tok_s']} ({cell_sum['cold_delta_pct']:+.2f}%)",
              flush=True)

    print("\n=== SEPARATE NSYS c=64 DECODE TRACE ===", flush=True)
    nsys_off = run_nsys_c64("c64_skip0_off", 0)
    nsys_on = run_nsys_c64("c64_skip1_on", 1)
    nsys_cmp = {
        "off": nsys_off,
        "on": nsys_on,
        "wall_delta_ms": round(nsys_on["decode_wall_ms"] - nsys_off["decode_wall_ms"], 2),
        "wall_delta_pct": round(100.0 * (nsys_on["decode_wall_ms"] / nsys_off["decode_wall_ms"] - 1.0), 2),
        "gpu_busy_delta_ms": round(nsys_on["gpu_busy_ms"] - nsys_off["gpu_busy_ms"], 2),
        "gpu_gap_delta_ms": round(nsys_on["gpu_gap_ms"] - nsys_off["gpu_gap_ms"], 2),
        "df2_launches_delta": nsys_on["df2_kernel_launches"] - nsys_off["df2_kernel_launches"],
        "df2_sum_ms_delta": round(nsys_on["df2_kernel_sum_ms"] - nsys_off["df2_kernel_sum_ms"], 3),
    }
    write_json(NSYS_OUT / "comparison.json", nsys_cmp)
    print("\nALL ABBA + NSYS COMPLETE!", flush=True)

if __name__ == "__main__":
    main()
