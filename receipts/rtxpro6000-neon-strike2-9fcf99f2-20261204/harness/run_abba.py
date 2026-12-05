#!/usr/bin/env python3
"""Item #167: Cold A/B/B/A 8K simultaneous-decode ABBA on RTX PRO 6000
Candidate Strike #2 (9fcf99f297383bf884e5a7d90bccd8a699cfeae8) vs Baseline RC1 (4e74c440c1feafe52050b5a7c81c3d1e988e2bcc).
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import threading
import time

ROOT = Path("/scratch/work/item167-neon-strike2-9fcf99f2")
ABBA_OUT = ROOT / "abba"
BASE = "/scratch/cas/72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a/basalt"
BASE_SHA = "72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a"
CAND = "/scratch/cas/077d82a37156ccd911f968c0b8fa6e5352ee30a4244604f923d66273a278b5f3/basalt"
CAND_SHA = "077d82a37156ccd911f968c0b8fa6e5352ee30a4244604f923d66273a278b5f3"
MODEL = "/scratch/models/jesdga--Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt"
DFLASH2 = "/data/hf/RadixArk--Qwen4-35B-A3B-Dflash2"
PROFILE = "/scratch/work/optbot84/src/data/profiles/qwen4exp-40x256.prof"
FIXTURES = Path("/scratch/work/lane1-pro6000/fixtures")

ENV = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0")
CTX = 8192
GEN = 128
EXP = "a3b_down_stream_min=65,df2_max_t=8"
BUILD_PROCS = {"nvcc", "ptxas", "cicc", "cc1plus", "nvlink", "gcc", "g++", "clang", "clang++"}
PAUSE_PROCS = BUILD_PROCS | {"ninja", "cmake", "ccache", "make", "ld", "ar"}


def pause_cpu_builds():
    paused = set()
    my_pid = os.getpid()
    for _ in range(8):
        out = subprocess.check_output(
            ["ps", "-u", str(os.getuid()), "-eo", "pid=,ppid=,stat=,comm="], text=True
        )
        rows = []
        children = defaultdict(list)
        info = {}
        for line in out.splitlines():
            parts = line.split(maxsplit=3)
            if len(parts) < 4:
                continue
            pid, ppid, st, comm = int(parts[0]), int(parts[1]), parts[2], parts[3].strip()
            info[pid] = (ppid, st, comm)
            children[ppid].append(pid)
            rows.append((pid, ppid, st, comm))
        roots = [pid for pid, _, st, comm in rows if comm in PAUSE_PROCS and pid != my_pid]
        targets = []
        seen = set()
        queue = list(roots)
        while queue:
            pid = queue.pop(0)
            if pid in seen or pid == my_pid:
                continue
            seen.add(pid)
            targets.append(pid)
            queue.extend(children.get(pid, []))
        newly = [pid for pid in targets if pid in info and info[pid][1][0] not in "TZ"]
        if not newly and not check_builds():
            break
        for pid in newly:
            try:
                os.kill(pid, 19)  # SIGSTOP
                paused.add(pid)
            except ProcessLookupError:
                pass
        time.sleep(0.2)
    return paused


def resume_cpu_builds(paused):
    for pid in sorted(paused):
        try:
            os.kill(pid, 18)  # SIGCONT
        except ProcessLookupError:
            pass


ARMS = (
    ("A1", "base", BASE),
    ("B1", "cand", CAND),
    ("B2", "cand", CAND),
    ("A2", "base", BASE),
)


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def make_panel(mode: str, c: int, reps: int = 2):
    spec = [("cold", "code")]
    for _ in range(reps):
        for wl in ("code", "prose", "structured"):
            spec.append(("steady", wl))
    panel = []
    for idx, (phase, wl) in enumerate(spec):
        raw = (FIXTURES / f"{CTX}-{wl}.ids").read_text().strip().split(",")
        assert len(raw) == CTX, f"Fixture {wl} len {len(raw)} != {CTX}"
        prompts = []
        for slot in range(c):
            p = list(raw)
            nonce = f"item167-abba:{mode}:c{c}:s{idx}:{wl}:slot{slot}"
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

    while len(done) < c or len(prompt_lens) < c:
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
    }


def run_arm(mode: str, c: int, arm_name: str, role: str, binary: str, panel):
    wait_gpu_idle()
    folder = ABBA_OUT / mode / f"c{c}" / arm_name
    folder.mkdir(parents=True, exist_ok=True)
    cmd = [
        binary, "--serve", "--model", MODEL, "--max-context", "8448",
        "--max-running", str(c), "--kv", "int8", "--ple-io", "direct",
        "--expert-cache", "10240", "--expert-profile", PROFILE, "--resident-experts",
        "--adapt-swaps", "0", "--peer-adapt-swaps", "0", "--prompt-cache", "0",
        "--suffix-draft", "0", "--ram-reserve-mib", "4096", "--vram-reserve-mib", "6200",
        "--checkpoint-pool-mib", "0", "--pool-workers", "4", "--prefill-cpu-share", "0",
        "--eos-ids", "2147483647", "--decode-timing",
        "--exp", EXP,
    ]
    if mode == "df2":
        cmd += ["--spec", "8", "--dflash2", DFLASH2]
    else:
        cmd += ["--spec", "0"]
    write_json(folder / "command.json", cmd)
    gpu_csv = folder / "gpu.csv"
    stop_watch = threading.Event()
    builds_seen = set()

    def watch_builds():
        while not stop_watch.is_set():
            builds_seen.update(check_builds())
            stop_watch.wait(1.0)

    paused_builds = pause_cpu_builds()
    if paused_builds:
        print(f"  [pause] SIGSTOPped {len(paused_builds)} CPU build procs for {mode} c={c} {arm_name}", flush=True)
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
            resume_cpu_builds(paused_builds)

    if builds_seen:
        raise RuntimeError(f"Concurrent build detected during {folder}: {sorted(builds_seen)}")

    facts = (folder / "wire.log").read_text()
    eng = (folder / "engine.log").read_text()
    assert "spill_experts=0 spill_total=10240" in facts, f"Expert spill in {folder}"
    if mode == "df2":
        assert "drafter: DFlash 2" in eng, f"DFlash2 not loaded in {folder}"

    req_drafts = [(int(a), int(b)) for a, b in re.findall(r"drafts accepted (\d+) of (\d+)", eng)]
    if len(req_drafts) == len(samples) * c:
        for i, s in enumerate(samples):
            chunk = req_drafts[i * c : (i + 1) * c]
            s["accepted_rows_total"] = sum(a for a, _ in chunk)
            s["offered_rows_total"] = sum(b for _, b in chunk)

    gpu_rows = [r.split(", ") for r in gpu_csv.read_text().splitlines() if len(r.split(", ")) == 6]
    min_free_vram = min(float(r[2]) for r in gpu_rows) if gpu_rows else None
    peak_used_vram = max(float(r[1]) for r in gpu_rows) if gpu_rows else None
    peak_temp = max(float(r[3]) for r in gpu_rows) if gpu_rows else None
    peak_power = max(float(r[4]) for r in gpu_rows if r[4] != "[N/A]") if gpu_rows else None
    power_limit = max(float(r[5]) for r in gpu_rows if r[5] != "[N/A]") if gpu_rows else None
    widths = sorted(set(map(int, re.findall(r"captured the batch window for (\d+) rows", eng))))

    steady = samples[1:]
    res = {
        "mode": mode,
        "c": c,
        "arm": arm_name,
        "role": role,
        "load_s": load_s,
        "captured_widths": widths,
        "min_free_vram_mib": min_free_vram,
        "peak_used_vram_mib": peak_used_vram,
        "peak_temp_c": peak_temp,
        "peak_power_w": peak_power,
        "power_limit_w": power_limit,
        "cold_sample": samples[0],
        "steady_samples": steady,
        "steady_median_tok_s": round(statistics.median(s["aggregate_tok_s"] for s in steady), 2),
        "steady_mean_tok_s": round(statistics.mean(s["aggregate_tok_s"] for s in steady), 2),
        "steady_median_ms_per_window": round(statistics.median(s["ms_per_window"] for s in steady), 3),
        "steady_median_passes_per_s": round(statistics.median(s["passes_per_s"] for s in steady), 3),
        "steady_median_dl": round(statistics.median(s["dl"] for s in steady), 4),
        "steady_drafts_accepted": sum(s["accepted_rows_total"] for s in steady),
        "steady_drafts_offered": sum(s["offered_rows_total"] for s in steady),
    }
    write_json(folder / "result.json", res)
    print(f"  [{mode} c={c} {arm_name}/{role}] steady_med={res['steady_median_tok_s']:.2f} tok/s "
          f"ms/win={res['steady_median_ms_per_window']:.3f} dl={res['steady_median_dl']:.3f} "
          f"drafts={res['steady_drafts_accepted']}/{res['steady_drafts_offered']} "
          f"vram_peak={peak_used_vram} MiB", flush=True)
    return res


def summarize_cell(arms: dict):
    st_med = {a: arms[a]["steady_median_tok_s"] for a in ("A1", "B1", "B2", "A2")}
    st_base_mean = statistics.mean((st_med["A1"], st_med["A2"]))
    st_base_best = max(st_med["A1"], st_med["A2"])
    st_cand_mean = statistics.mean((st_med["B1"], st_med["B2"]))
    st_delta_vs_mean = 100.0 * (st_cand_mean / st_base_mean - 1.0)
    st_delta_vs_best = 100.0 * (st_cand_mean / st_base_best - 1.0)

    rng = random.Random(167)
    rates = {a: [s["aggregate_tok_s"] for s in arms[a]["steady_samples"]] for a in ("A1", "B1", "B2", "A2")}
    eff_mean = []
    eff_best = []
    n = len(rates["A1"])
    for _ in range(10000):
        idx = rng.choices(range(n), k=n)
        m = {a: statistics.median(rates[a][i] for i in idx) for a in rates}
        b_mean = statistics.mean((m["B1"], m["B2"]))
        eff_mean.append(100.0 * (b_mean / statistics.mean((m["A1"], m["A2"])) - 1.0))
        eff_best.append(100.0 * (b_mean / max(m["A1"], m["A2"]) - 1.0))
    eff_mean.sort()
    eff_best.sort()

    return {
        "steady_arm_median_tok_s": st_med,
        "steady_base_mean_tok_s": round(st_base_mean, 2),
        "steady_base_best_tok_s": round(st_base_best, 2),
        "steady_cand_mean_tok_s": round(st_cand_mean, 2),
        "steady_delta_vs_mean_pct": round(st_delta_vs_mean, 2),
        "steady_delta_vs_best_pct": round(st_delta_vs_best, 2),
        "steady_ci95_vs_mean_pct": [round(eff_mean[250], 2), round(eff_mean[9750], 2)],
        "steady_ci95_vs_best_pct": [round(eff_best[250], 2), round(eff_best[9750], 2)],
        "steady_ms_per_window": {a: arms[a]["steady_median_ms_per_window"] for a in ("A1", "B1", "B2", "A2")},
        "steady_passes_per_s": {a: arms[a]["steady_median_passes_per_s"] for a in ("A1", "B1", "B2", "A2")},
        "steady_dl": {a: arms[a]["steady_median_dl"] for a in ("A1", "B1", "B2", "A2")},
        "steady_drafts_accepted": {a: arms[a]["steady_drafts_accepted"] for a in ("A1", "B1", "B2", "A2")},
        "steady_drafts_offered": {a: arms[a]["steady_drafts_offered"] for a in ("A1", "B1", "B2", "A2")},
        "peak_used_vram_mib": {a: arms[a]["peak_used_vram_mib"] for a in ("A1", "B1", "B2", "A2")},
        "min_free_vram_mib": {a: arms[a]["min_free_vram_mib"] for a in ("A1", "B1", "B2", "A2")},
        "peak_temp_c": {a: arms[a]["peak_temp_c"] for a in ("A1", "B1", "B2", "A2")},
        "peak_power_w": {a: arms[a]["peak_power_w"] for a in ("A1", "B1", "B2", "A2")},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["plain", "df2"], required=True)
    ap.add_argument("--concurrencies", required=True, help="Comma-separated concurrencies")
    ap.add_argument("--reps", type=int, default=2, help="Steady workload repetitions (3 workloads/rep)")
    args = ap.parse_args()

    assert sha256_file(BASE) == BASE_SHA, "BASE sha mismatch"
    assert sha256_file(CAND) == CAND_SHA, "CAND sha mismatch"
    cs = [int(x) for x in args.concurrencies.split(",")]
    summary_path = ABBA_OUT / f"summary-{args.mode}.json"
    summary = {
        "mode": args.mode,
        "base_sha256": BASE_SHA,
        "cand_sha256": CAND_SHA,
        "ctx": CTX,
        "gen": GEN,
        "exp": EXP,
        "reps": args.reps,
        "cells": {},
    }
    for c in cs:
        cell_sum_path = ABBA_OUT / args.mode / f"c{c}" / "summary.json"
        if cell_sum_path.exists():
            cell = json.loads(cell_sum_path.read_text())
            summary["cells"][f"c{c}"] = cell
            write_json(summary_path, summary)
            print(f"=== SKIP {args.mode} c={c} (already completed: vs_mean={cell['steady_delta_vs_mean_pct']:+.2f}%) ===", flush=True)
            continue
        print(f"=== ABBA {args.mode} c={c} (ctx={CTX}, gen={GEN}, steady={args.reps*3}) ===", flush=True)
        panel = make_panel(args.mode, c, reps=args.reps)
        arms = {}
        for arm_name, role, binary in ARMS:
            for attempt in range(3):
                try:
                    arms[arm_name] = run_arm(args.mode, c, arm_name, role, binary, panel)
                    break
                except RuntimeError as e:
                    if "Concurrent build detected" in str(e) and attempt < 2:
                        print(f"  [retry] {e}; re-pausing and retrying {args.mode} c={c} {arm_name} (attempt {attempt+2}/3)", flush=True)
                        continue
                    raise
        cell = summarize_cell(arms)
        summary["cells"][f"c{c}"] = cell
        write_json(cell_sum_path, cell)
        write_json(summary_path, summary)
        print(f">>> SUMMARY {args.mode} c={c}: base_mean={cell['steady_base_mean_tok_s']} -> cand_mean={cell['steady_cand_mean_tok_s']} "
              f"(vs_mean={cell['steady_delta_vs_mean_pct']:+.2f}% CI95={cell['steady_ci95_vs_mean_pct']}, "
              f"vs_best={cell['steady_delta_vs_best_pct']:+.2f}% CI95={cell['steady_ci95_vs_best_pct']})", flush=True)


if __name__ == "__main__":
    main()
