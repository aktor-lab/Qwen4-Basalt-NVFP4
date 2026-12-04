#!/usr/bin/env python3
"""Item #149: Tier-3 8K exact greedy parity on RTX PRO 6000 (4cec02b5 vs 4e74c440).
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path("/scratch/work/item149-lm-head-q80-wide-m64-tier3")
OUT = ROOT / "parity"
BASE = "/scratch/cas/72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a/basalt"
BASE_SHA = "72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a"
CAND = "/scratch/cas/73538289a77b04ed2a8d1257eac6fcf8137bae9cfb413b2ff6ce65f32390f84e/basalt"
CAND_SHA = "73538289a77b04ed2a8d1257eac6fcf8137bae9cfb413b2ff6ce65f32390f84e"
MODEL = "/scratch/models/jesdga--Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt"
DFLASH2 = "/data/hf/RadixArk--Qwen4-35B-A3B-Dflash2"
PROFILE = "/scratch/work/optbot84/src/data/profiles/qwen4exp-40x256.prof"
FIXTURES = Path("/scratch/work/lane1-pro6000/fixtures")

ENV = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0")
CTX = 8192
GEN = 64
WORKLOADS = ("code", "prose", "structured")
EXP = "a3b_down_stream_min=65,df2_max_t=8"
CONCURRENCIES = (1, 4, 16, 64)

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

def make_8k_prompt(tag: str, slot: int) -> str:
    wl = WORKLOADS[slot % len(WORKLOADS)]
    raw = (FIXTURES / f"{CTX}-{wl}.ids").read_text().strip().split(",")
    assert len(raw) == CTX, f"Fixture {wl} length {len(raw)} != {CTX}"
    prompt = list(raw)
    nonce = f"item149-parity:{tag}:{slot}"
    prompt[20] = str(1000 + int(hashlib.sha256(nonce.encode()).hexdigest()[:8], 16) % 50000)
    prompt[21] = str(1000 + slot)
    return ",".join(prompt)

def build_cmd(binary: str, max_running: int, spec_mode: str):
    cmd = [
        binary, "--serve", "--model", MODEL, "--max-context", "8448",
        "--max-running", str(max_running), "--kv", "int8", "--ple-io", "direct",
        "--expert-cache", "10240", "--expert-profile", PROFILE, "--resident-experts",
        "--adapt-swaps", "0", "--peer-adapt-swaps", "0", "--prompt-cache", "0",
        "--suffix-draft", "0", "--ram-reserve-mib", "4096", "--vram-reserve-mib", "6200",
        "--checkpoint-pool-mib", "0", "--pool-workers", "4", "--prefill-cpu-share", "0",
        "--eos-ids", "2147483647", "--decode-timing", "--deterministic-parity",
        "--exp", EXP,
    ]
    if spec_mode == "df2":
        cmd += ["--spec", "8", "--dflash2", DFLASH2]
    else:
        cmd += ["--spec", "0"]
    return cmd

def run_cell(tag: str, binary: str, c: int, spec_mode: str, prompts: list, gen: int):
    wait_gpu_idle()
    folder = OUT / spec_mode / f"c{c}" / tag
    folder.mkdir(parents=True, exist_ok=True)
    cmd = build_cmd(binary, c, spec_mode)
    write_json(folder / "command.json", cmd)
    t0 = time.monotonic()
    with (folder / "engine.log").open("w") as stderr, (folder / "wire.log").open("w", buffering=1) as wire:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=stderr, text=True, env=ENV, bufsize=1)
        def read():
            line = proc.stdout.readline()
            if not line or line.startswith(("ERR", "BWAIT")):
                raise RuntimeError(f"{folder}: {line.strip() or 'engine exited'}")
            wire.write(line)
            return line.split()
        ids = [[] for _ in range(c)]
        pending = []
        admitted = set()
        done = set()
        prompt_lens = []
        try:
            while read()[:1] != ["READY"]:
                pass
            if c == 1:
                proc.stdin.write(f"GEN {gen} temperature=0 seed=42 {prompts[0]}\n")
            else:
                for slot in range(c):
                    more = " more=1" if slot + 1 < c else ""
                    proc.stdin.write(f"BGEN {slot} {gen} temperature=0 seed=42{more} {prompts[slot]}\n")
            proc.stdin.flush()
            while len(done) < c:
                row = read()
                if not row:
                    continue
                head, *fields = row
                if head == "T":
                    pending.extend(map(int, fields))
                elif head == "BADM":
                    slot = int(fields[0])
                    ids[slot].extend(pending)
                    pending.clear()
                    admitted.add(slot)
                elif head == "BT":
                    ids[int(fields[0])].extend(map(int, fields[1:]))
                elif head == "BDONE":
                    slot, count = map(int, fields[:2])
                    if count != len(ids[slot]):
                        raise RuntimeError(f"BDONE count mismatch slot {slot}: {count} vs {len(ids[slot])}")
                    done.add(slot)
                elif head == "DONE":
                    prompt_lens.append(int(fields[1]))
                    if c == 1:
                        ids[0] = list(pending)
                        pending.clear()
                        done.add(0)
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            if proc.wait(timeout=60) != 0:
                raise RuntimeError(f"Nonzero exit in {folder}")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            wait_gpu_idle()

    facts = (folder / "wire.log").read_text()
    log = (folder / "engine.log").read_text()
    write_json(folder / "ids.json", ids)
    assert all(len(row) == gen for row in ids), f"Short ids in {folder}"
    assert c == 1 or len(admitted) == c, f"Admitted {len(admitted)}/{c} in {folder}"
    assert all(pl == CTX for pl in prompt_lens) and len(prompt_lens) == c, f"Bad prompt lens in {folder}: {prompt_lens[:5]}"
    assert "spill_experts=0 spill_total=10240" in facts, f"Residency spill in {folder}"
    assert "deterministic parity:" in log, f"No deterministic parity in {folder}"
    if spec_mode == "df2":
        assert "drafter: DFlash 2" in log, f"DFlash2 not loaded in {folder}"
    drafts = re.findall(r"drafts accepted (\d+) of (\d+)", log)
    return ids, {
        "seconds": round(time.monotonic() - t0, 2),
        "drafts_accepted": sum(int(a) for a, _ in drafts),
        "drafts_proposed": sum(int(b) for _, b in drafts),
        "captured_widths": sorted(set(map(int, re.findall(r"captured the batch window for (\d+) rows", log)))),
    }

def compare_ids(ref, cand):
    total = sum(len(r) for r in ref)
    equal = sum(x == y for r, c in zip(ref, cand) for x, y in zip(r, c))
    first_diff = [next((i for i, (x, y) in enumerate(zip(r, c)) if x != y), None) for r, c in zip(ref, cand)]
    return {"equal": equal, "total": total, "all_match": equal == total, "first_diff": first_diff}

def main():
    assert sha256_file(BASE) == BASE_SHA, "BASE sha mismatch"
    assert sha256_file(CAND) == CAND_SHA, "CAND sha mismatch"
    results = {
        "base_sha256": BASE_SHA,
        "cand_sha256": CAND_SHA,
        "ctx": CTX,
        "gen": GEN,
        "exp": EXP,
        "cells": {},
        "total_equal": 0,
        "total_tokens": 0,
        "all_pass": True,
    }
    for c in CONCURRENCIES:
        prompts = [make_8k_prompt(f"c{c}", s) for s in range(c)]
        base_plain_ids, base_plain_meta = run_cell("base", BASE, c, "plain", prompts, GEN)
        cand_plain_ids, cand_plain_meta = run_cell("cand", CAND, c, "plain", prompts, GEN)
        cmp_plain = compare_ids(base_plain_ids, cand_plain_ids)
        print(f"[PARITY plain c={c}] {cmp_plain['equal']}/{cmp_plain['total']} match={cmp_plain['all_match']} "
              f"base={base_plain_meta['seconds']}s cand={cand_plain_meta['seconds']}s", flush=True)
        results["cells"][f"plain_c{c}"] = {
            "mode": "plain", "c": c,
            "base": base_plain_meta, "cand": cand_plain_meta,
            "vs_base_same_mode": cmp_plain,
        }
        results["total_equal"] += cmp_plain["equal"]
        results["total_tokens"] += cmp_plain["total"]
        if not cmp_plain["all_match"]:
            results["all_pass"] = False
            write_json(OUT / "summary.json", results)
            sys.exit(1)

        base_df2_ids, base_df2_meta = run_cell("base", BASE, c, "df2", prompts, GEN)
        cand_df2_ids, cand_df2_meta = run_cell("cand", CAND, c, "df2", prompts, GEN)
        cmp_df2 = compare_ids(base_df2_ids, cand_df2_ids)
        cmp_df2_vs_plain = compare_ids(base_plain_ids, cand_df2_ids)
        print(f"[PARITY df2   c={c}] {cmp_df2['equal']}/{cmp_df2['total']} match={cmp_df2['all_match']} "
              f"(vs plain: {cmp_df2_vs_plain['equal']}/{cmp_df2_vs_plain['total']}) "
              f"drafts base={base_df2_meta['drafts_accepted']}/{base_df2_meta['drafts_proposed']} "
              f"cand={cand_df2_meta['drafts_accepted']}/{cand_df2_meta['drafts_proposed']}", flush=True)
        results["cells"][f"df2_c{c}"] = {
            "mode": "df2", "c": c,
            "base": base_df2_meta, "cand": cand_df2_meta,
            "vs_base_same_mode": cmp_df2,
            "vs_base_plain": cmp_df2_vs_plain,
        }
        results["total_equal"] += cmp_df2["equal"]
        results["total_tokens"] += cmp_df2["total"]
        if not cmp_df2["all_match"] or not cmp_df2_vs_plain["all_match"]:
            results["all_pass"] = False
            write_json(OUT / "summary.json", results)
            sys.exit(1)

    write_json(OUT / "summary.json", results)
    print(f"PARITY ALL PASS: {results['total_equal']}/{results['total_tokens']} exact token IDs", flush=True)

if __name__ == "__main__":
    main()
