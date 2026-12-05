#!/usr/bin/env python3
"""Compare greedy wire token IDs for internal run on the exact RC1 pack."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
BASE = "/scratch/cas/72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a/basalt"
MODEL = "/scratch/models/jesdga--Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt"
DFLASH2 = "/data/hf/RadixArk--Qwen4-35B-A3B-Dflash2"
PROFILE = ROOT / "src/data/profiles/qwen4exp-40x256.prof"
FIXTURES = Path("/scratch/work/lane1-pro6000/fixtures")
OUT = ROOT / "parity"
ENV = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0")
GEN = 128
PROMPTS = [(FIXTURES / f"{name}.ids").read_text().strip() for name in ("conv", "struct", "prose", "code")]

def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")

def gpu_idle():
    active = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True, env=ENV,
    ).strip()
    if active:
        raise RuntimeError(f"GPU 0 has compute PIDs {active}")

def run(arm, binary, mode, concurrency):
    gpu_idle()
    folder = OUT / f"{mode}-c{concurrency}-{arm}"
    folder.mkdir(parents=True, exist_ok=True)
    df2 = mode.startswith("df2")
    df2_width = 40 if mode == "df2-wide" else 8
    cmd = [
        binary, "--serve", "--model", MODEL, "--max-context", "8448",
        "--max-running", str(concurrency), "--kv", "int8", "--ple-io", "direct",
        "--expert-cache", "10240", "--expert-profile", str(PROFILE), "--resident-experts",
        "--adapt-swaps", "0", "--peer-adapt-swaps", "0", "--prompt-cache", "0",
        "--suffix-draft", "0", "--ram-reserve-mib", "4096", "--vram-reserve-mib", "6200",
        "--checkpoint-pool-mib", "0", "--pool-workers", "4", "--prefill-cpu-share", "0",
        "--eos-ids", "2147483647", "--decode-timing", "--deterministic-parity",
        "--exp", f"a3b_down_stream_min=65,df2_max_t={df2_width}",
    ]
    cmd += ["--spec", "8", "--dflash2", DFLASH2] if df2 else ["--spec", "0"]
    write_json(folder / "command.json", cmd)
    start = time.monotonic()
    with (folder / "engine.log").open("w") as stderr, (folder / "wire.log").open("w", buffering=1) as wire:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=stderr, text=True, env=ENV, bufsize=1)
        def read():
            line = proc.stdout.readline()
            if not line or line.startswith(("ERR", "BWAIT")):
                raise RuntimeError(f"{folder.name}: {line.strip() or 'engine exited'}")
            wire.write(line)
            return line.split()
        ids = [[] for _ in range(concurrency)]
        pending = []
        admitted = set()
        done = set()
        try:
            while read()[:1] != ["READY"]:
                pass
            if concurrency == 1:
                proc.stdin.write(f"GEN {GEN} temperature=0 seed=42 {PROMPTS[0]}\n")
            else:
                for slot in range(concurrency):
                    more = " more=1" if slot + 1 < concurrency else ""
                    prompt = PROMPTS[slot % len(PROMPTS)]
                    # A unique, deterministic seed token makes every slot a separate sequence.
                    prompt = f"{prompt} {1000 + slot}"
                    proc.stdin.write(f"BGEN {slot} {GEN} temperature=0 seed=42{more} {prompt}\n")
            proc.stdin.flush()
            while len(done) < concurrency:
                row = read()
                if not row:
                    continue
                tag, *fields = row
                if tag == "T":
                    pending.extend(map(int, fields))
                elif tag == "BADM":
                    slot = int(fields[0])
                    ids[slot].extend(pending)
                    pending.clear()
                    admitted.add(slot)
                elif tag == "BT":
                    ids[int(fields[0])].extend(map(int, fields[1:]))
                elif tag == "BDONE":
                    slot, count = map(int, fields[:2])
                    if count != len(ids[slot]):
                        raise RuntimeError(f"Incorrect BDONE count for slot {slot} in {folder.name}")
                    done.add(slot)
                elif tag == "DONE" and concurrency == 1:
                    ids[0] = pending
                    done.add(0)
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            if proc.wait(timeout=45) != 0:
                raise RuntimeError(f"Nonzero server exit for {folder.name}")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    facts = (folder / "wire.log").read_text()
    log = (folder / "engine.log").read_text()
    write_json(folder / "ids.json", ids)
    if any(len(row) != GEN for row in ids) or (concurrency > 1 and len(admitted) != concurrency):
        raise RuntimeError(f"Incomplete token IDs or slot admissions in {folder.name}")
    if "spill_experts=0 spill_total=10240" not in facts:
        raise RuntimeError(f"GPU expert residency changed in {folder.name}")
    if "deterministic parity:" not in log or (concurrency > 1 and "fixed batch scheduling" not in log):
        raise RuntimeError(f"Deterministic batch scheduling not observed in {folder.name}")
    if df2 and "drafter: DFlash 2" not in log:
        raise RuntimeError(f"DFlash2 did not load in {folder.name}")
    draft = re.findall(r"drafts accepted (\d+) of (\d+)", log)
    return ids, dict(seconds=round(time.monotonic() - start, 2),
                     drafts_accepted=sum(int(x) for x, _ in draft),
                     drafts_proposed=sum(int(x) for _, x in draft),
                     captured_widths=sorted(set(map(int, re.findall(r"captured the batch window for (\d+) rows", log)))),
                     groups=re.findall(r"basalt batch: round groups: (.+)", log)[-2:])

def main():
    summary = {}
    OUT.mkdir(exist_ok=True)
    for concurrency in (1, 4, 16, 64):
        for mode in ("plain", "df2"):
            control, a = run("base", BASE, mode, concurrency)
            changed, b = run("candidate", sys.argv[1], mode, concurrency)
            first_diff = [next((i for i, (x, y) in enumerate(zip(ref, cand)) if x != y), None)
                          for ref, cand in zip(control, changed)]
            total = concurrency * GEN
            equal = sum(x == y for ref, cand in zip(control, changed) for x, y in zip(ref, cand))
            key = f"{mode}-c{concurrency}"
            summary[key] = dict(equal=equal, total=total, first_diff=first_diff, baseline=a, candidate=b)
            write_json(OUT / "summary.json", summary)
            print(f"{key}: {equal}/{total} equal", flush=True)
            if equal != total:
                raise SystemExit(1)

if __name__ == "__main__":
    main()
