#!/usr/bin/env python3
"""Cold ABBA with aligned batch decode and verified 8,192-token inputs on the Basalt wire."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import statistics
import subprocess
import threading
import time

from parity import BASE, DFLASH2, ENV, FIXTURES, MODEL, PROFILE, ROOT, gpu_idle, write_json

OUT = ROOT / "abba"
CTX = 8192
GEN = 256
WORKLOADS = ("code", "prose", "structured")
MATRIX = {"plain": (8, 16, 32, 64), "df2": (1, 4, 8, 16, 32, 64)}
ARMS = ("A1", "B1", "B2", "A2")
BUILD_PROCESS = {"nvcc", "ptxas", "cicc", "cc1plus", "nvlink", "gcc", "g++", "clang", "clang++"}

class BuildOverlap(RuntimeError):
    pass

def check_builds():
    active = subprocess.check_output(["ps", "-eo", "stat=,comm="], text=True)
    return [command for line in active.splitlines() for state, command in [line.split(maxsplit=1)]
            if state[0] not in "TZ" and command in BUILD_PROCESS]

def prompt_panel(mode, c):
    panel = []
    for rep in range(2):
        for workload in WORKLOADS:
            raw = (FIXTURES / f"{CTX}-{workload}.ids").read_text().strip().split(",")
            if len(raw) != CTX or any(not token.isdigit() for token in raw):
                raise ValueError(f"{workload}: invalid calibrated input")
            prompts = []
            for slot in range(c):
                prompt = list(raw)
                # Change one context token while preserving exact length and the chat-template suffix.
                nonce = f"item115-v1:{mode}:{c}:{rep}:{workload}:{slot}"
                prompt[20] = str(1000 + int(hashlib.sha256(nonce.encode()).hexdigest()[:8], 16) % 50000)
                prompt[21] = str(1000 + rep * 100 + slot)
                prompts.append(",".join(prompt))
            panel.append((rep, workload, prompts))
    return panel

def run_sample(proc, read, prompts, nout):
    count = len(prompts)
    tokens = defaultdict(list)
    admitted = set()
    seen_valid_prompts = []
    done = set()
    preempt = 0
    pending = []
    start = time.monotonic_ns()
    if count == 1:
        proc.stdin.write(f"GEN {nout} temperature=0 seed=42 {prompts[0]}\n")
    else:
        for i, prompt in enumerate(prompts):
            more = " more=1" if i + 1 < count else ""
            proc.stdin.write(f"BGEN {i} {nout} temperature=0 seed=42{more} {prompt}\n")
    proc.stdin.flush()
    while len(done) < count:
        row, instant = read()
        if not row:
            continue
        tag, *fields = row
        if tag == "T":
            values = [(instant, len(fields))]
            if count == 1:
                tokens[0].extend(values)
            else:
                pending.extend(values)
        elif tag == "BADM":
            slot = int(fields[0])
            tokens[slot].extend(pending)
            pending.clear()
            admitted.add(slot)
        elif tag == "BT":
            tokens[int(fields[0])].append((instant, len(fields) - 1))
        elif tag == "BDONE":
            slot, length = map(int, fields[:2])
            if nout != length:
                raise RuntimeError(f"short generation at slot {slot}: {length}/{nout}")
            done.add(slot)
        elif tag == "DONE":
            reported = int(fields[1])
            seen_valid_prompts.append(reported)
            if reported != CTX:
                raise RuntimeError(f"wrong engine prompt length: {reported} tokens")
            if count == 1:
                if int(fields[0]) != nout:
                    raise RuntimeError(f"short solo generation: {fields[0]}/{nout}")
                done.add(0)
        elif tag == "INFO":
            preempt = max(preempt, *(int(v.split("=", 1)[1]) for v in fields
                                      if v.startswith(("preemptions=", "preempted="))), 0)
    if len(seen_valid_prompts) != count or (count > 1 and len(admitted) != count) or preempt:
        raise RuntimeError(f"Invalid panel admission: {len(seen_valid_prompts)}/{count} prompts, "
                           f"{len(admitted)} admitted, {preempt} preemptions")
    if any(sum(n for _, n in tokens[i]) != nout for i in range(count)):
        raise RuntimeError("Wire token count does not match all generation counts")
    seconds = lambda ns: ns / 1e9
    first = [tokens[i][0][0] for i in range(count)]
    last = [tokens[i][-1][0] for i in range(count)]
    rates = [(nout - 1) / seconds(last[i] - first[i]) for i in range(count)]
    lo, hi = max(first), min(last)
    synchronized = sum(n for lines in tokens.values() for stamp, n in lines if lo < stamp <= hi)
    if synchronized < 0.75 * count * (nout - 1):
        raise RuntimeError(f"Insufficient simultaneous decode: {synchronized}/{count * (nout - 1)} tokens")
    return dict(prompt_tokens=seen_valid_prompts, completion_tokens=nout * count,
                ttft_s=[seconds(t - start) for t in first], aggregate_tokens_per_s=sum(rates),
                overlapping_tokens_per_s=synchronized / seconds(hi - lo),
                overlapping_tokens=synchronized, decode_tokens=count * (nout - 1),
                e2e_tokens_per_s=nout * count / seconds(max(last) - start))

def run_arm(mode, count, arm, binary, panel):
    problems = check_builds()
    if problems:
        raise BuildOverlap(f"CPU builds active: {problems}")
    gpu_idle()
    folder = OUT / mode / f"c{count}" / arm
    folder.mkdir(parents=True, exist_ok=True)
    cmd = [
        binary, "--serve", "--model", MODEL, "--max-context", "16384", "--max-running", str(count),
        "--kv", "int8", "--ple-io", "direct", "--expert-cache", "10240", "--expert-profile", str(PROFILE),
        "--resident-experts", "--adapt-swaps", "0", "--peer-adapt-swaps", "0", "--prompt-cache", "0",
        "--suffix-draft", "0", "--checkpoint-pool-mib", "0", "--ram-reserve-mib", "4096",
        "--vram-reserve-mib", "6200", "--pool-workers", "4", "--prefill-cpu-share", "0", "--decode-timing",
        "--eos-ids", "2147483647", "--exp", "df2_max_t=8,a3b_down_stream_min=65",
    ]
    cmd += ["--spec", "8", "--dflash2", DFLASH2] if mode == "df2" else ["--spec", "0"]
    write_json(folder / "command.json", cmd)
    print(f"{mode} c={count} {arm} loading", flush=True)
    stop_build_watch = threading.Event()
    concurrent_builds = set()

    def watch_builds():
        while not stop_build_watch.wait(0.5):
            concurrent_builds.update(check_builds())

    build_watcher = threading.Thread(target=watch_builds, daemon=True)
    build_watcher.start()
    load_start = time.monotonic()
    with (folder / "engine.log").open("w") as stderr, (folder / "wire.log").open("w", buffering=1) as wire, \
         (folder / "gpu.csv").open("w") as gpu_log:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=stderr, text=True, env=ENV, bufsize=1)
        gpu_monitor = subprocess.Popen(
            ["nvidia-smi", "-i", "0", "-lms", "250", "--format=csv,noheader,nounits",
             "--query-gpu=timestamp,memory.used,temperature.gpu,clocks.sm,power.draw,utilization.gpu"],
            stdout=gpu_log, env=ENV)
        def read():
            line = proc.stdout.readline()
            stamp = time.monotonic_ns()
            if not line or line.startswith(("ERR", "BWAIT")):
                raise RuntimeError(f"{folder}: {line.strip() or 'engine exited'}")
            wire.write(line)
            return line.split(), stamp
        samples = []
        try:
            while read()[0][:1] != ["READY"]:
                pass
            load_s = time.monotonic() - load_start
            warmup = []
            for prompt in panel[0][2]:
                parts = prompt.split(",")
                parts[22] = "1756"
                warmup.append(",".join(parts))
            run_sample(proc, read, warmup, 32)
            for rep, workload, prompts in panel:
                problems = check_builds()
                if problems:
                    raise BuildOverlap(f"CPU builds active before {workload}: {problems}")
                sample = run_sample(proc, read, prompts, GEN)
                problems = check_builds()
                if problems:
                    raise BuildOverlap(f"CPU builds active after {workload}: {problems}")
                samples.append(dict(rep=rep, workload=workload, **sample))
                print(f"{mode} c={count} {arm} {workload}/{rep}: "
                      f"{sample['aggregate_tokens_per_s']:.2f} tok/s aggregate", flush=True)
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            if proc.wait(timeout=45) != 0:
                raise RuntimeError(f"Nonzero server exit in {folder}")
        finally:
            stop_build_watch.set()
            build_watcher.join()
            gpu_monitor.terminate()
            gpu_monitor.wait(timeout=15)
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    if concurrent_builds:
        raise BuildOverlap(f"CPU build overlapped ABBA arm {folder}: {sorted(concurrent_builds)}")
    facts = (folder / "wire.log").read_text()
    engine = (folder / "engine.log").read_text()
    gpu = [line.split(", ") for line in (folder / "gpu.csv").read_text().splitlines()]
    if "spill_experts=0 spill_total=10240" not in facts:
        raise RuntimeError(f"GPU expert residency changed in {folder}")
    if mode == "df2" and "drafter: DFlash 2" not in engine:
        raise RuntimeError(f"DFlash2 did not load in {folder}")
    result = dict(arm=arm, load_s=load_s, samples=samples,
                  peak_vram_mib=max(float(row[1]) for row in gpu if len(row) == 6),
                  peak_temp_c=max(float(row[2]) for row in gpu if len(row) == 6),
                  peak_power_w=max(float(row[4]) for row in gpu if len(row) == 6 and row[4] != "[N/A]"),
                  widths=sorted(set(map(int, re.findall(r"captured the batch window for (\d+) rows", engine)))))
    write_json(folder / "result.json", result)
    return result

def summarize(arms):
    key = "aggregate_tokens_per_s"
    rates = {arm: [sample[key] for sample in record["samples"]] for arm, record in arms.items()}
    center = {arm: statistics.median(values) for arm, values in rates.items()}
    best_control = max(center["A1"], center["A2"])
    candidate = statistics.mean((center["B1"], center["B2"]))
    rng = random.Random(115)
    effect = []
    for _ in range(10000):
        draws = rng.choices(range(len(rates["A1"])), k=len(rates["A1"]))
        med = {arm: statistics.median(values[i] for i in draws) for arm, values in rates.items()}
        effect.append(100 * (statistics.mean((med["B1"], med["B2"])) / max(med["A1"], med["A2"]) - 1))
    effect.sort()
    return dict(arm_median_tokens_per_s=center, best_control=best_control, candidate=candidate,
                delta_pct=100 * (candidate / best_control - 1), ci95_pct=[effect[250], effect[9750]],
                peak_vram_mib={arm: record["peak_vram_mib"] for arm, record in arms.items()},
                captured_widths={arm: record["widths"] for arm, record in arms.items()})

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--calibrate-prompts", action="store_true", required=True,
                        help="Size and validate each token-ID fixture and verify wire prompt counts")
    args = parser.parse_args()
    parity = json.loads((ROOT / "parity" / "summary.json").read_text())
    if len(parity) != 8 or any(cell["equal"] != cell["total"] for cell in parity.values()):
        raise RuntimeError("Complete exact parity is required before ABBA")
    OUT.mkdir(exist_ok=True)
    summary = OUT / "summary.json"
    if summary.exists():
        results = json.loads(summary.read_text())
        if results["candidate_binary"] != args.candidate:
            raise RuntimeError("ABBA candidate changed during a resumed run")
    else:
        results = dict(started_at=datetime.now(timezone.utc).isoformat(), lease_epoch=13,
                       candidate_binary=args.candidate, prompt_tokens=CTX, output_tokens=GEN,
                       answer_room=0, six_samples_per_arm=True, cells={})
    for mode, counts in MATRIX.items():
        for count in counts:
            cell = f"{mode}-c{count}"
            if cell in results["cells"]:
                continue
            cell_dir = OUT / mode / f"c{count}"
            if cell_dir.exists():
                cell_dir.rename(cell_dir.with_name(f"{cell_dir.name}-void-{int(time.time())}"))
            panel = prompt_panel(mode, count)
            arms = {arm: run_arm(mode, count, arm, BASE if arm.startswith("A") else args.candidate, panel)
                    for arm in ARMS}
            results["cells"][cell] = summarize(arms)
            write_json(summary, results)

if __name__ == "__main__":
    try:
        main()
    except BuildOverlap as exc:
        print(f"ABBA paused: {exc}", flush=True)
        raise SystemExit(75) from exc
