#!/usr/bin/env python3
"""Item #237: matched-control exact greedy parity of CallitaCrushes arm5 (f8139c09, CAS abb5f468)
vs untouched RC1 4e74c440 (CAS 72cc3331) + identical df2_c4_cap=8,df2_busy_slots=8 on RTX PRO 6000 (sm_120).
Derived from the Item #222 harness. Two BGEN rounds per batched cell (round 2 reuses slots with permuted
workloads, which is where Item #215 saw the CAP-induced slot-0 flip).
Upstream credit: CallitaCrushes/blackwell-builder-lab (MIT, 132aba88).
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path("/scratch/work/item237-callita-perflag-f8139c09")
OUT = ROOT / "parity"
BASE = "/scratch/cas/72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a/basalt"
BASE_SHA = "72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a"
CAND = "/scratch/cas/abb5f468783a45e25acec0225c209794f67b99c998827eadadda7babca903f1f/basalt"
CAND_SHA = "abb5f468783a45e25acec0225c209794f67b99c998827eadadda7babca903f1f"
MODEL = "/scratch/models/jesdga--Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt"
DFLASH2 = "/data/hf/RadixArk--Qwen4-35B-A3B-Dflash2"
PROFILE = "/scratch/src/basalt-rc2-unified/data/profiles/qwen4exp-40x256.prof"
FIXTURES = Path("/scratch/work/lane1-pro6000/fixtures")

ENV = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0")
CTX = 8192
GEN = 128
WORKLOADS = ("code", "prose", "structured")
BASE_EXP = "a3b_down_stream_min=65,df2_max_t=40,df2_solo_policy=0,q80p_2048=1"
CAP = "df2_c4_cap=8,df2_busy_slots=8"
CTRL_EXP = f"{BASE_EXP},{CAP}"
ARM5_EXP = (f"{BASE_EXP},q80p_center_seed=1,batch_vhead_screen=1,fp4_head_evict=1,"
            f"df2_reorder_sel=1,df2_graph_upload=1,{CAP}")
CONCURRENCIES = (1, 4, 8, 16)
MODES = ("df2", "plain")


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
    out = ""
    for _ in range(120):
        out = subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            text=True, env=ENV,
        ).strip()
        if not out:
            return
        time.sleep(0.5)
    raise RuntimeError(f"GPU 0 busy: {out}")


def make_8k_prompt(tag: str, slot: int, wl: str) -> str:
    raw = (FIXTURES / f"{CTX}-{wl}.ids").read_text().strip().split(",")
    assert len(raw) == CTX, f"Fixture {wl} length {len(raw)} != {CTX}"
    prompt = list(raw)
    nonce = f"item237-parity:{tag}:{wl}:{slot}"
    prompt[20] = str(1000 + int(hashlib.sha256(nonce.encode()).hexdigest()[:8], 16) % 50000)
    prompt[21] = str(1000 + slot)
    return ",".join(prompt)


def build_cmd(binary: str, max_running: int, spec_mode: str, exp: str):
    cmd = [
        binary, "--serve", "--model", MODEL, "--max-context", "8704",
        "--max-running", str(max_running), "--kv", "int8", "--ple-io", "direct",
        "--expert-cache", "10240", "--expert-profile", PROFILE, "--resident-experts",
        "--adapt-swaps", "0", "--peer-adapt-swaps", "0", "--prompt-cache", "0",
        "--suffix-draft", "0", "--ram-reserve-mib", "4096", "--vram-reserve-mib", "6200",
        "--checkpoint-pool-mib", "0", "--pool-workers", "4", "--prefill-cpu-share", "0",
        "--eos-ids", "2147483647", "--decode-timing", "--deterministic-parity",
        "--exp", exp,
    ]
    if spec_mode == "df2":
        cmd += ["--spec", "8", "--dflash2", DFLASH2]
    else:
        cmd += ["--spec", "0"]
    return cmd


def run_bgen_round(proc, read, plan, gen):
    ids = {s: [] for s, _ in plan}
    pending = []
    admitted, done = set(), set()
    prompt_lens = []
    for k, (slot, prompt) in enumerate(plan):
        more = " more=1" if k + 1 < len(plan) else ""
        proc.stdin.write(f"BGEN {slot} {gen} temperature=0 seed=42{more} {prompt}\n")
    proc.stdin.flush()
    while len(done) < len(plan) or len(prompt_lens) < len(plan):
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
    assert len(admitted) == len(plan), f"Admitted {len(admitted)}/{len(plan)}"
    assert all(pl == CTX for pl in prompt_lens), f"Bad prompt lens: {prompt_lens[:5]}"
    assert all(len(ids[s]) == gen for s, _ in plan), "Short BGEN ids"
    return ids


def run_gen_multi(proc, read, prompts, gen):
    all_ids, per_prompt_drafts = [], []
    for p in prompts:
        pending, prompt_lens = [], []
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


def rounds_for(c: int):
    """c=1: 3 solo GENs (code/prose/structured). c>1: 2 BGEN rounds, round 2 permuted workloads."""
    if c == 1:
        return [[(0, make_8k_prompt("c1", i, wl)) for i, wl in enumerate(WORKLOADS)]]
    r1 = [(s, make_8k_prompt(f"c{c}r1", s, WORKLOADS[s % 3])) for s in range(c)]
    r2 = [(s, make_8k_prompt(f"c{c}r2", s, WORKLOADS[(s + 1) % 3])) for s in range(c)]
    return [r1, r2]


def run_cell(tag: str, binary: str, exp: str, c: int, mode: str):
    folder = OUT / mode / f"c{c}" / tag
    if (folder / "ids.json").exists() and (folder / "meta.json").exists():
        print(f"  [reuse] {mode} c={c} {tag}", flush=True)
        return json.loads((folder / "ids.json").read_text()), json.loads((folder / "meta.json").read_text())
    wait_gpu_idle()
    folder.mkdir(parents=True, exist_ok=True)
    cmd = build_cmd(binary, c, mode, exp)
    write_json(folder / "command.json", cmd)
    t0 = time.monotonic()
    ids = []
    per_prompt_drafts = None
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
            for plan in rounds_for(c):
                if c == 1:
                    got, per_prompt_drafts = run_gen_multi(proc, read, [p for _, p in plan], GEN)
                    ids.extend(got)
                else:
                    m = run_bgen_round(proc, read, plan, GEN)
                    ids.extend(m[s] for s in range(c))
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
    if mode == "df2":
        assert "drafter: DFlash 2" in log, f"DFlash2 not loaded in {folder}"
    drafts = [(int(a), int(b)) for a, b in re.findall(r"drafts accepted (\d+) of (\d+)", log)]
    meta = {
        "seconds": round(time.monotonic() - t0, 2),
        "exp": exp,
        "resident_experts": "10240/10240 (0 spill)",
        "drafts_accepted": sum(a for a, _ in drafts),
        "drafts_proposed": sum(b for _, b in drafts),
        "per_request_drafts": per_prompt_drafts or [list(x) for x in drafts],
    }
    write_json(folder / "meta.json", meta)
    return ids, meta


def compare_ids(ref, cand):
    total = sum(len(r) for r in ref)
    equal = sum(x == y for r, c in zip(ref, cand) for x, y in zip(r, c))
    first_diff = [next((i for i, (x, y) in enumerate(zip(r, c)) if x != y), None) for r, c in zip(ref, cand)]
    bad_rows = [i for i, fd in enumerate(first_diff) if fd is not None]
    return {"equal": equal, "total": total, "all_match": equal == total and len(ref) == len(cand),
            "diff_rows": bad_rows, "first_diff": {str(i): first_diff[i] for i in bad_rows}}


def main():
    assert sha256_file(BASE) == BASE_SHA, "BASE sha mismatch"
    assert sha256_file(CAND) == CAND_SHA, "CAND sha mismatch"
    results = {"base_sha256": BASE_SHA, "cand_sha256": CAND_SHA, "ctx": CTX, "gen": GEN,
               "ctrl_exp": CTRL_EXP, "cand_exp": ARM5_EXP, "cells": {},
               "total_equal": 0, "total_tokens": 0, "all_pass": True}
    plain_ref = {}
    for mode in ("plain", "df2"):
        for c in CONCURRENCIES:
            b_ids, b_m = run_cell("base_ctrl", BASE, CTRL_EXP, c, mode)
            k_ids, k_m = run_cell("cand_arm5", CAND, ARM5_EXP, c, mode)
            cmp = compare_ids(b_ids, k_ids)
            d_exact = (b_m["drafts_accepted"], b_m["drafts_proposed"]) == (k_m["drafts_accepted"], k_m["drafts_proposed"])
            cell = {"mode": mode, "c": c, "rounds": len(rounds_for(c)), "base": b_m, "cand": k_m,
                    "vs_matched_ctrl": cmp, "drafts_exact_match": d_exact}
            if mode == "plain":
                plain_ref[c] = b_ids
            else:
                # informational: DF2 vs plain (cross-mode identity is not gated; see Item #215/#219)
                cell["cand_df2_vs_ctrl_plain_info"] = {k: v for k, v in compare_ids(plain_ref[c], k_ids).items()
                                                      if k in ("equal", "total", "all_match")}
                cell["ctrl_df2_vs_ctrl_plain_info"] = {k: v for k, v in compare_ids(plain_ref[c], b_ids).items()
                                                      if k in ("equal", "total", "all_match")}
            results["cells"][f"{mode}_c{c}"] = cell
            results["total_equal"] += cmp["equal"]
            results["total_tokens"] += cmp["total"]
            print(f"[PARITY {mode:5s} c={c:2d}] {cmp['equal']}/{cmp['total']} match={cmp['all_match']} "
                  f"drafts base={b_m['drafts_accepted']}/{b_m['drafts_proposed']} "
                  f"cand={k_m['drafts_accepted']}/{k_m['drafts_proposed']} exact={d_exact} "
                  f"t={b_m['seconds']}/{k_m['seconds']}s", flush=True)
            write_json(OUT / "summary.json", results)
            if not (cmp["all_match"] and d_exact):
                results["all_pass"] = False
                write_json(OUT / "summary.json", results)
                print("PARITY FAIL — stopping", flush=True)
                sys.exit(1)
    write_json(OUT / "summary.json", results)
    print(f"EXACT PARITY ALL PASS: {results['total_equal']}/{results['total_tokens']}", flush=True)


if __name__ == "__main__":
    main()
