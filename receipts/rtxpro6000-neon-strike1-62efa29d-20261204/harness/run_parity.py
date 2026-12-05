#!/usr/bin/env python3
"""Item #185: Tier-3 8K exact greedy parity on RTX PRO 6000 Blackwell (188 SMs, sm_120).
Candidate Strike #1 (62efa29daa75f19cee7ca64c5e4896ee6bc0cf24) vs Baseline RC1 (4e74c440c1feafe52050b5a7c81c3d1e988e2bcc).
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

ROOT = Path("/scratch/work/item185-neon-strike1-62efa29d")
OUT = ROOT / "parity"
BASE = "/scratch/cas/72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a/basalt"
BASE_SHA = "72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a"
CAND = "/scratch/cas/41e9be2326a904bf58dcdea1f31c8441d98c778098187072927a8b703e209c4c/basalt"
CAND_SHA = "41e9be2326a904bf58dcdea1f31c8441d98c778098187072927a8b703e209c4c"
MODEL = "/scratch/models/jesdga--Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt"
DFLASH2 = "/data/hf/RadixArk--Qwen4-35B-A3B-Dflash2"
PROFILE = "/scratch/work/optbot84/src/data/profiles/qwen4exp-40x256.prof"
FIXTURES = Path("/scratch/work/lane1-pro6000/fixtures")

ENV = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0")
CTX = 8192
GEN = 128
WORKLOADS = ("code", "prose", "structured")
EXP = "a3b_down_stream_min=65,df2_max_t=8"
PLAIN_CONCURRENCIES = (8, 16, 32, 64)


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


def make_8k_prompt(tag: str, slot: int, wl: str | None = None) -> str:
    wl = wl or WORKLOADS[slot % len(WORKLOADS)]
    raw = (FIXTURES / f"{CTX}-{wl}.ids").read_text().strip().split(",")
    assert len(raw) == CTX, f"Fixture {wl} length {len(raw)} != {CTX}"
    prompt = list(raw)
    nonce = f"item185-parity:{tag}:{wl}:{slot}"
    prompt[20] = str(1000 + int(hashlib.sha256(nonce.encode()).hexdigest()[:8], 16) % 50000)
    prompt[21] = str(1000 + slot)
    return ",".join(prompt)


def build_cmd(binary: str, max_running: int, spec_mode: str):
    cmd = [
        binary, "--serve", "--model", MODEL, "--max-context", "8704",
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


def run_bgen_phase(proc, read, prompts: list, gens: list):
    c = len(prompts)
    ids = [[] for _ in range(c)]
    pending = []
    admitted = set()
    done = set()
    prompt_lens = []
    for slot in range(c):
        more = " more=1" if slot + 1 < c else ""
        proc.stdin.write(f"BGEN {slot} {gens[slot]} temperature=0 seed=42{more} {prompts[slot]}\n")
    proc.stdin.flush()
    while len(done) < c or len(prompt_lens) < c:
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
    assert all(len(ids[s]) == gens[s] for s in range(c)), f"Short BGEN ids: {[len(x) for x in ids]}"
    assert len(admitted) == c, f"Admitted {len(admitted)}/{c}"
    assert all(pl == CTX for pl in prompt_lens) and len(prompt_lens) == c, f"Bad prompt lens: {prompt_lens[:5]}"
    return ids


def run_gen_multi(proc, read, prompts: list, gen: int):
    all_ids = []
    per_prompt_drafts = []
    for p in prompts:
        pending = []
        prompt_lens = []
        proc.stdin.write(f"GEN {gen} temperature=0 seed=42 {p}\n")
        proc.stdin.flush()
        while not prompt_lens:
            row = read()
            if not row:
                continue
            head, *fields = row
            if head == "T":
                pending.extend(map(int, fields))
            elif head == "DONE":
                prompt_lens.append(int(fields[1]))
                if len(fields) >= 7:
                    per_prompt_drafts.append([int(fields[5]), int(fields[6])])
        assert len(pending) == gen, f"Short solo GEN ids: {len(pending)}/{gen}"
        assert prompt_lens == [CTX], f"Bad solo prompt len: {prompt_lens}"
        all_ids.append(pending)
    return all_ids, per_prompt_drafts


def parse_pdl_counts(log: str) -> dict:
    pdl = {}
    for m in re.finditer(r"captured the (\d+)-token window[^,]*,\s*(\d+)\s+programmatic dependent launches", log):
        pdl[f"T{m.group(1)}"] = int(m.group(2))
    return pdl


def run_cell(tag: str, binary: str, c: int, spec_mode: str, prompts: list, gen: int, solo_multi: bool = False):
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

        try:
            while read()[:1] != ["READY"]:
                pass
            per_prompt_drafts = None
            if solo_multi:
                ids, per_prompt_drafts = run_gen_multi(proc, read, prompts, gen)
            else:
                ids = run_bgen_phase(proc, read, prompts, [gen] * c)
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
    assert "spill_experts=0 spill_total=10240" in facts, f"Residency spill in {folder}"
    assert "deterministic parity:" in log, f"No deterministic parity in {folder}"
    if spec_mode == "df2":
        assert "drafter: DFlash 2" in log, f"DFlash2 not loaded in {folder}"
    drafts = [(int(a), int(b)) for a, b in re.findall(r"drafts accepted (\d+) of (\d+)", log)]
    return ids, {
        "seconds": round(time.monotonic() - t0, 2),
        "resident_experts": "10240/10240 (0 spill)",
        "drafts_accepted": sum(a for a, _ in drafts),
        "drafts_proposed": sum(b for _, b in drafts),
        "per_prompt_drafts": per_prompt_drafts or [list(x) for x in drafts],
        "pdl_launches": parse_pdl_counts(log),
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

    # 1. c=1 solo plain (3 workloads x 128 tok = 384 tok) + c=1 solo DF2 (3 workloads x 128 tok = 384 tok + cold A/A)
    c1_prompts = [make_8k_prompt("c1", i, wl) for i, wl in enumerate(WORKLOADS)]
    base_p1, base_p1_m = run_cell("base", BASE, 1, "plain", c1_prompts, GEN, solo_multi=True)
    cand_p1, cand_p1_m = run_cell("cand", CAND, 1, "plain", c1_prompts, GEN, solo_multi=True)
    cmp_p1 = compare_ids(base_p1, cand_p1)
    print(f"[PARITY plain c=1 (3 wls)] {cmp_p1['equal']}/{cmp_p1['total']} match={cmp_p1['all_match']} "
          f"pdl base={base_p1_m['pdl_launches']} cand={cand_p1_m['pdl_launches']}", flush=True)
    results["cells"]["plain_c1"] = {
        "mode": "plain", "c": 1, "workloads": list(WORKLOADS),
        "base": base_p1_m, "cand": cand_p1_m, "vs_base_same_mode": cmp_p1,
    }
    results["total_equal"] += cmp_p1["equal"]
    results["total_tokens"] += cmp_p1["total"]
    if not cmp_p1["all_match"]:
        results["all_pass"] = False
        write_json(OUT / "summary.json", results)
        sys.exit(1)

    base_d1, base_d1_m = run_cell("base", BASE, 1, "df2", c1_prompts, GEN, solo_multi=True)
    cand_d1, cand_d1_m = run_cell("cand", CAND, 1, "df2", c1_prompts, GEN, solo_multi=True)
    cand_d1_aa, cand_d1_aa_m = run_cell("cand_aa", CAND, 1, "df2", c1_prompts, GEN, solo_multi=True)
    cmp_d1 = compare_ids(base_d1, cand_d1)
    cmp_d1_plain = compare_ids(base_p1, cand_d1)
    cmp_d1_aa = compare_ids(cand_d1, cand_d1_aa)
    drafts_exact = (
        base_d1_m["per_prompt_drafts"] == cand_d1_m["per_prompt_drafts"] == cand_d1_aa_m["per_prompt_drafts"]
        and cand_d1_m["drafts_accepted"] > 0 and cand_d1_m["drafts_proposed"] > 0
    )
    print(f"[PARITY df2   c=1 (3 wls)] vs_base_df2={cmp_d1['equal']}/{cmp_d1['total']} "
          f"vs_plain={cmp_d1_plain['equal']}/{cmp_d1_plain['total']} "
          f"cold_aa={cmp_d1_aa['equal']}/{cmp_d1_aa['total']} "
          f"drafts base={base_d1_m['drafts_accepted']}/{base_d1_m['drafts_proposed']} "
          f"cand={cand_d1_m['drafts_accepted']}/{cand_d1_m['drafts_proposed']} "
          f"aa={cand_d1_aa_m['drafts_accepted']}/{cand_d1_aa_m['drafts_proposed']} exact={drafts_exact}", flush=True)
    print(f"  [PDL df2 c=1] base={base_d1_m['pdl_launches']} cand={cand_d1_m['pdl_launches']}", flush=True)
    results["cells"]["df2_c1"] = {
        "mode": "df2", "c": 1, "workloads": list(WORKLOADS),
        "base": base_d1_m, "cand": cand_d1_m, "cand_aa": cand_d1_aa_m,
        "vs_base_same_mode": cmp_d1, "vs_base_plain": cmp_d1_plain, "cand_cold_aa": cmp_d1_aa,
        "drafts_exact_match": drafts_exact,
    }
    results["total_equal"] += cmp_d1["equal"] + cmp_d1_aa["equal"]
    results["total_tokens"] += cmp_d1["total"] + cmp_d1_aa["total"]
    if not (cmp_d1["all_match"] and cmp_d1_plain["all_match"] and cmp_d1_aa["all_match"] and drafts_exact):
        results["all_pass"] = False
        write_json(OUT / "summary.json", results)
        sys.exit(1)

    # 2. c=8, 16, 32, 64 plain (--spec 0) simultaneous BGEN
    for c in PLAIN_CONCURRENCIES:
        prompts = [make_8k_prompt(f"c{c}", s) for s in range(c)]
        base_ids, base_meta = run_cell("base", BASE, c, "plain", prompts, GEN, solo_multi=False)
        cand_ids, cand_meta = run_cell("cand", CAND, c, "plain", prompts, GEN, solo_multi=False)
        cmp_c = compare_ids(base_ids, cand_ids)
        print(f"[PARITY plain c={c}] {cmp_c['equal']}/{cmp_c['total']} match={cmp_c['all_match']} "
              f"base={base_meta['seconds']}s cand={cand_meta['seconds']}s", flush=True)
        results["cells"][f"plain_c{c}"] = {
            "mode": "plain", "c": c,
            "base": base_meta, "cand": cand_meta, "vs_base_same_mode": cmp_c,
        }
        results["total_equal"] += cmp_c["equal"]
        results["total_tokens"] += cmp_c["total"]
        if not cmp_c["all_match"]:
            results["all_pass"] = False
            write_json(OUT / "summary.json", results)
            sys.exit(1)

    write_json(OUT / "summary.json", results)
    print(f"EXACT PARITY ALL PASS: {results['total_equal']}/{results['total_tokens']} exact token IDs (0 diffs, 10,240/10,240 resident)", flush=True)


if __name__ == "__main__":
    main()
