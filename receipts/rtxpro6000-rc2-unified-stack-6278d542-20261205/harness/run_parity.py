#!/usr/bin/env python3
"""Item #204: Unified RC2 Champion Stack Exact Greedy + Item #129 Slot-0 Parity on RTX PRO 6000 (sm_120).
Candidate RC2: 6278d54247f615a6103b7b917b87d6d173cfa13d (CAS a47d58bb...)
Baseline  RC1: 4e74c440c1feafe52050b5a7c81c3d1e988e2bcc (CAS 72cc3331...)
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

ROOT = Path("/scratch/work/item204-rc2-unified-stack")
OUT = ROOT / "parity"
BASE = "/scratch/cas/72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a/basalt"
BASE_SHA = "72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a"
CAND = "/scratch/cas/a47d58bbc9809a7a7ae15f059e13b695d5f1ec0420c3652a3b64054925b97b0f/basalt"
CAND_SHA = "a47d58bbc9809a7a7ae15f059e13b695d5f1ec0420c3652a3b64054925b97b0f"
MODEL = "/scratch/models/jesdga--Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt"
DFLASH2 = "/data/hf/RadixArk--Qwen4-35B-A3B-Dflash2"
PROFILE = "/scratch/src/basalt-rc2-unified/data/profiles/qwen4exp-40x256.prof"
FIXTURES = Path("/scratch/work/lane1-pro6000/fixtures")
SLOT0_FIXTURES = Path("/scratch/work/item192-optbot176-54714cdb/fixtures")

ENV = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0")
CTX = 8192
GEN = 128
WORKLOADS = ("code", "prose", "structured")
EXP = "a3b_down_stream_min=65,df2_max_t=8"
BATCH_CONCURRENCIES = (4, 8, 16, 32, 64)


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


def make_8k_prompt(tag: str, slot: int, wl: str | None = None) -> str:
    wl = wl or WORKLOADS[slot % len(WORKLOADS)]
    raw = (FIXTURES / f"{CTX}-{wl}.ids").read_text().strip().split(",")
    assert len(raw) == CTX, f"Fixture {wl} length {len(raw)} != {CTX}"
    prompt = list(raw)
    nonce = f"item204-parity:{tag}:{wl}:{slot}"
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


def parse_pdl_counts(log: str) -> dict:
    pdl = {}
    for m in re.finditer(r"captured the (\d+)-token window[^,]*,\s*(\d+)\s+programmatic dependent launches", log):
        pdl[f"T{m.group(1)}"] = int(m.group(2))
    return pdl


def run_bgen_round(proc, read, plan: list[tuple[int, str]], gen: int) -> dict[int, list[int]]:
    ids: dict[int, list[int]] = {s: [] for s, _ in plan}
    pending: list[int] = []
    admitted: set[int] = set()
    done: set[int] = set()
    prompt_lens: list[int] = []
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
    assert len(prompt_lens) == len(plan) and all(pl == CTX for pl in prompt_lens), f"Bad prompt lens: {prompt_lens[:5]}"
    assert all(len(ids[s]) == gen for s, _ in plan), f"Short BGEN ids: {[(s, len(ids[s])) for s, _ in plan]}"
    return ids


def run_gen_multi(proc, read, prompts: list[str], gen: int):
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


def run_cell(tag: str, binary: str, c: int, spec_mode: str, prompts: list[str], gen: int, solo_multi: bool = False):
    folder = OUT / spec_mode / f"c{c}" / tag
    if (folder / "ids.json").exists() and (folder / "meta.json").exists():
        print(f"  [reuse] {spec_mode} c={c} {tag}", flush=True)
        return json.loads((folder / "ids.json").read_text()), json.loads((folder / "meta.json").read_text())
    wait_gpu_idle()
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
                id_map = run_bgen_round(proc, read, [(s, prompts[s]) for s in range(c)], gen)
                ids = [id_map[s] for s in range(c)]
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
    meta = {
        "seconds": round(time.monotonic() - t0, 2),
        "resident_experts": "10240/10240 (0 spill)",
        "drafts_accepted": sum(a for a, _ in drafts),
        "drafts_proposed": sum(b for _, b in drafts),
        "per_prompt_drafts": per_prompt_drafts or [list(x) for x in drafts],
        "pdl_launches": parse_pdl_counts(log),
        "captured_widths": sorted(set(map(int, re.findall(r"captured the batch window for (\d+) rows", log)))),
    }
    write_json(folder / "meta.json", meta)
    return ids, meta


def run_c1_fresh_oracle(tag: str, binary: str, spec_mode: str, prompts: list[str], gen: int):
    """Run each c=1 prompt in its own brand-new process (avoids 4e74c440 solo_leave PLE leak)."""
    all_ids = []
    per_prompt_drafts = []
    tot_s = 0.0
    pdl = {}
    for idx, p in enumerate(prompts):
        ids, meta = run_cell(f"{tag}_p{idx}", binary, 1, spec_mode, [p], gen, solo_multi=True)
        all_ids.append(ids[0])
        per_prompt_drafts.extend(meta["per_prompt_drafts"])
        tot_s += meta["seconds"]
        pdl = meta["pdl_launches"]
    return all_ids, {
        "seconds": round(tot_s, 2),
        "resident_experts": "10240/10240 (0 spill)",
        "drafts_accepted": sum(a for a, _ in per_prompt_drafts),
        "drafts_proposed": sum(b for _, b in per_prompt_drafts),
        "per_prompt_drafts": per_prompt_drafts,
        "pdl_launches": pdl,
    }


def run_slot0_session(tag: str, binary: str, spec_mode: str, fx: list[str]):
    """Item #129 slot-0 parity: single process running w1 -> w8 -> w8perm."""
    folder = OUT / "slot0" / f"{tag}_{spec_mode}"
    if (folder / "rounds.json").exists() and (folder / "meta.json").exists():
        print(f"  [reuse] slot0 {tag}_{spec_mode}", flush=True)
        raw = json.loads((folder / "rounds.json").read_text())
        return {r: {int(k): v for k, v in d.items()} for r, d in raw.items()}, json.loads((folder / "meta.json").read_text())
    wait_gpu_idle()
    folder.mkdir(parents=True, exist_ok=True)
    cmd = build_cmd(binary, 8, spec_mode)
    write_json(folder / "command.json", cmd)
    t0 = time.monotonic()
    rounds_out = {}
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
            for rname, plan in [
                ("w1", [(0, fx[0])]),
                ("w8", [(s, fx[s]) for s in range(8)]),
                ("w8perm", [(s, fx[7 - s]) for s in range(8)]),
            ]:
                rounds_out[rname] = run_bgen_round(proc, read, plan, GEN)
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
    write_json(folder / "rounds.json", {r: {str(k): v for k, v in d.items()} for r, d in rounds_out.items()})
    assert "spill_experts=0 spill_total=10240" in facts, f"Residency spill in {folder}"
    drafts = [(int(a), int(b)) for a, b in re.findall(r"drafts accepted (\d+) of (\d+)", log)]
    meta = {
        "seconds": round(time.monotonic() - t0, 2),
        "resident_experts": "10240/10240 (0 spill)",
        "drafts_accepted": sum(a for a, _ in drafts),
        "drafts_proposed": sum(b for _, b in drafts),
    }
    write_json(folder / "meta.json", meta)
    return rounds_out, meta


def compare_ids(ref, cand):
    total = sum(len(r) for r in ref)
    equal = sum(x == y for r, c in zip(ref, cand) for x, y in zip(r, c))
    first_diff = [next((i for i, (x, y) in enumerate(zip(r, c)) if x != y), None) for r, c in zip(ref, cand)]
    return {"equal": equal, "total": total, "all_match": equal == total, "first_diff": first_diff}


def compare_one(a: list[int], b: list[int]):
    eq = sum(x == y for x, y in zip(a, b))
    fd = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    return {"equal": eq, "total": len(a), "all_match": a == b, "first_diff": fd}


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
        "slot0": {},
        "total_equal": 0,
        "total_tokens": 0,
        "all_pass": True,
    }

    # --- PART 1: c=1 solo (3 workloads x 128 tok = 384 tok/mode) ---
    c1_prompts = [make_8k_prompt("c1", i, wl) for i, wl in enumerate(WORKLOADS)]
    base_p1, base_p1_m = run_c1_fresh_oracle("base_fresh", BASE, "plain", c1_prompts, GEN)
    cand_p1, cand_p1_m = run_cell("cand_multi", CAND, 1, "plain", c1_prompts, GEN, solo_multi=True)
    cmp_p1 = compare_ids(base_p1, cand_p1)
    print(f"[PARITY plain c=1] {cmp_p1['equal']}/{cmp_p1['total']} match={cmp_p1['all_match']} "
          f"pdl base={base_p1_m['pdl_launches']} cand={cand_p1_m['pdl_launches']}", flush=True)
    results["cells"]["plain_c1"] = {
        "mode": "plain", "c": 1, "workloads": list(WORKLOADS),
        "base_fresh": base_p1_m, "cand_multi": cand_p1_m, "vs_base_fresh": cmp_p1,
    }
    results["total_equal"] += cmp_p1["equal"]
    results["total_tokens"] += cmp_p1["total"]
    if not cmp_p1["all_match"]:
        results["all_pass"] = False
        write_json(OUT / "summary.json", results)
        sys.exit(1)

    base_d1, base_d1_m = run_c1_fresh_oracle("base_fresh", BASE, "df2", c1_prompts, GEN)
    cand_d1, cand_d1_m = run_cell("cand_multi", CAND, 1, "df2", c1_prompts, GEN, solo_multi=True)
    cand_d1_aa, cand_d1_aa_m = run_cell("cand_aa", CAND, 1, "df2", c1_prompts, GEN, solo_multi=True)
    cmp_d1 = compare_ids(base_d1, cand_d1)
    cmp_d1_plain = compare_ids(base_p1, cand_d1)
    cmp_d1_aa = compare_ids(cand_d1, cand_d1_aa)
    drafts_exact = (
        base_d1_m["per_prompt_drafts"] == cand_d1_m["per_prompt_drafts"] == cand_d1_aa_m["per_prompt_drafts"]
        and cand_d1_m["drafts_accepted"] > 0 and cand_d1_m["drafts_proposed"] > 0
    )
    print(f"[PARITY df2   c=1] vs_base_fresh={cmp_d1['equal']}/{cmp_d1['total']} "
          f"vs_plain={cmp_d1_plain['equal']}/{cmp_d1_plain['total']} "
          f"cold_aa={cmp_d1_aa['equal']}/{cmp_d1_aa['total']} "
          f"drafts base={base_d1_m['drafts_accepted']}/{base_d1_m['drafts_proposed']} "
          f"cand={cand_d1_m['drafts_accepted']}/{cand_d1_m['drafts_proposed']} exact={drafts_exact}", flush=True)
    print(f"  [PDL df2 c=1] base={base_d1_m['pdl_launches']} cand={cand_d1_m['pdl_launches']}", flush=True)
    results["cells"]["df2_c1"] = {
        "mode": "df2", "c": 1, "workloads": list(WORKLOADS),
        "base_fresh": base_d1_m, "cand_multi": cand_d1_m, "cand_aa": cand_d1_aa_m,
        "vs_base_fresh": cmp_d1, "vs_base_plain": cmp_d1_plain, "cand_cold_aa": cmp_d1_aa,
        "drafts_exact_match": drafts_exact,
    }
    results["total_equal"] += cmp_d1["equal"] + cmp_d1_aa["equal"]
    results["total_tokens"] += cmp_d1["total"] + cmp_d1_aa["total"]
    if not (cmp_d1["all_match"] and cmp_d1_plain["all_match"] and cmp_d1_aa["all_match"] and drafts_exact):
        results["all_pass"] = False
        write_json(OUT / "summary.json", results)
        sys.exit(1)

    # --- PART 2: c=4, 8, 16, 32, 64 simultaneous BGEN in BOTH Plain and DFlash2 ---
    for c in BATCH_CONCURRENCIES:
        prompts = [make_8k_prompt(f"c{c}", s) for s in range(c)]
        base_p, base_pm = run_cell("base", BASE, c, "plain", prompts, GEN, solo_multi=False)
        cand_p, cand_pm = run_cell("cand", CAND, c, "plain", prompts, GEN, solo_multi=False)
        cmp_p = compare_ids(base_p, cand_p)
        print(f"[PARITY plain c={c:2d}] {cmp_p['equal']}/{cmp_p['total']} match={cmp_p['all_match']} "
              f"base={base_pm['seconds']}s cand={cand_pm['seconds']}s", flush=True)
        results["cells"][f"plain_c{c}"] = {
            "mode": "plain", "c": c, "base": base_pm, "cand": cand_pm, "vs_base_same_mode": cmp_p,
        }
        results["total_equal"] += cmp_p["equal"]
        results["total_tokens"] += cmp_p["total"]
        if not cmp_p["all_match"]:
            results["all_pass"] = False
            write_json(OUT / "summary.json", results)
            sys.exit(1)

        base_d, base_dm = run_cell("base", BASE, c, "df2", prompts, GEN, solo_multi=False)
        cand_d, cand_dm = run_cell("cand", CAND, c, "df2", prompts, GEN, solo_multi=False)
        cmp_d = compare_ids(base_d, cand_d)
        cmp_dp = compare_ids(base_p, cand_d)
        d_exact = (base_dm["drafts_accepted"] == cand_dm["drafts_accepted"] and
                   base_dm["drafts_proposed"] == cand_dm["drafts_proposed"])
        print(f"[PARITY df2   c={c:2d}] vs_base_df2={cmp_d['equal']}/{cmp_d['total']} "
              f"vs_plain={cmp_dp['equal']}/{cmp_dp['total']} "
              f"drafts base={base_dm['drafts_accepted']}/{base_dm['drafts_proposed']} "
              f"cand={cand_dm['drafts_accepted']}/{cand_dm['drafts_proposed']} exact={d_exact}", flush=True)
        results["cells"][f"df2_c{c}"] = {
            "mode": "df2", "c": c, "base": base_dm, "cand": cand_dm,
            "vs_base_same_mode": cmp_d, "vs_base_plain": cmp_dp, "drafts_exact_match": d_exact,
        }
        results["total_equal"] += cmp_d["equal"]
        results["total_tokens"] += cmp_d["total"]
        if not (cmp_d["all_match"] and cmp_dp["all_match"] and d_exact):
            results["all_pass"] = False
            write_json(OUT / "summary.json", results)
            sys.exit(1)

    # --- PART 3: Item #129 Slot-0 Admission Parity (w1 -> w8 -> w8perm) in Plain and DF2 ---
    fx8 = [(SLOT0_FIXTURES / f"f{i:02d}.ids").read_text().strip() for i in range(8)]
    s0_res = {}
    cand_rounds_by_mode = {}
    for mode in ("plain", "df2"):
        br, bm = run_slot0_session("base", BASE, mode, fx8)
        cr, cm = run_slot0_session("cand", CAND, mode, fx8)
        cand_rounds_by_mode[mode] = cr
        c_w8s0_vs_w1 = compare_one(cr["w1"][0], cr["w8"][0])
        c_w8ps7_vs_w1 = compare_one(cr["w1"][0], cr["w8perm"][7])
        c_w8s0_vs_w8ps7 = compare_one(cr["w8"][0], cr["w8perm"][7])
        b_w8s0_vs_w1 = compare_one(br["w1"][0], br["w8"][0])
        b_w8ps7_vs_w1 = compare_one(br["w1"][0], br["w8perm"][7])
        cross_all = all(cr["w8"][s] == cr["w8perm"][7 - s] for s in range(8))
        print(f"[SLOT0 {mode:5s}] cand w8_s0==w1: {c_w8s0_vs_w1['equal']}/128 | "
              f"w8perm_s7==w1: {c_w8ps7_vs_w1['equal']}/128 | "
              f"w8_s0==w8perm_s7: {c_w8s0_vs_w8ps7['equal']}/128 | all8_perm={cross_all} | "
              f"base w8_s0==w1: {b_w8s0_vs_w1['equal']}/128", flush=True)
        s0_res[mode] = {
            "base_meta": bm, "cand_meta": cm,
            "cand_w8_s0_vs_w1": c_w8s0_vs_w1,
            "cand_w8perm_s7_vs_w1": c_w8ps7_vs_w1,
            "cand_w8_s0_vs_w8perm_s7": c_w8s0_vs_w8ps7,
            "cand_all8_w8_eq_w8perm": cross_all,
            "base_w8_s0_vs_w1_bug_repro": b_w8s0_vs_w1,
            "base_w8perm_s7_vs_w1": b_w8ps7_vs_w1,
        }
        if not (c_w8s0_vs_w1["all_match"] and c_w8ps7_vs_w1["all_match"] and c_w8s0_vs_w8ps7["all_match"] and cross_all):
            results["slot0"] = s0_res
            results["all_pass"] = False
            write_json(OUT / "summary.json", results)
            sys.exit(1)

    c_p = [cand_rounds_by_mode["plain"]["w1"][0]] + [cand_rounds_by_mode["plain"]["w8"][s] for s in range(8)] + [cand_rounds_by_mode["plain"]["w8perm"][s] for s in range(8)]
    c_d = [cand_rounds_by_mode["df2"]["w1"][0]] + [cand_rounds_by_mode["df2"]["w8"][s] for s in range(8)] + [cand_rounds_by_mode["df2"]["w8perm"][s] for s in range(8)]
    cmp_s0_cross = compare_ids(c_p, c_d)
    s0_res["cand_df2_vs_plain_all17"] = cmp_s0_cross
    print(f"[SLOT0 cross] cand df2 == cand plain across all 17 slots: {cmp_s0_cross['equal']}/{cmp_s0_cross['total']} match={cmp_s0_cross['all_match']}", flush=True)
    results["slot0"] = s0_res
    results["total_equal"] += cmp_s0_cross["equal"]
    results["total_tokens"] += cmp_s0_cross["total"]
    if not cmp_s0_cross["all_match"]:
        results["all_pass"] = False
        write_json(OUT / "summary.json", results)
        sys.exit(1)

    write_json(OUT / "summary.json", results)
    print(f"PART A+B EXACT PARITY ALL PASS: {results['total_equal']}/{results['total_tokens']} exact token IDs (0 diffs, 10,240/10,240 resident)", flush=True)


if __name__ == "__main__":
    main()
