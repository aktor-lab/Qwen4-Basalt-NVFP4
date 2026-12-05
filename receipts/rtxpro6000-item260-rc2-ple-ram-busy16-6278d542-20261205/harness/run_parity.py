#!/usr/bin/env python3
"""Item #260: exact greedy parity of --ple-io ram (B_rc2_ram), --ple-io ram + df2_busy_slots=16 (C_rc2_ram_busy16)
and --ple-io ram + df2_max_t=40,df2_busy_slots=16 (D_rc2_ram_t40_busy16, DF2 only) vs --ple-io direct (A_rc2_direct)
on the untouched Unified RC2 6278d542 binary (CAS a47d58bb), RTX PRO 6000 (sm_120). Derived from the Item #250 harness.
B vs A is gated on tokens + draft counts; C/D vs A tokens are gated, draft counts informational (busy_slots=16 turns
DF2 drafting off at >=16 running slots; df2_max_t changes the batched DF2 window budget).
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

ROOT = Path("/scratch/work/item260-rc2-ple-ram-busy16-6278d542")
OUT = ROOT / "parity"
BIN = "/scratch/cas/a47d58bbc9809a7a7ae15f059e13b695d5f1ec0420c3652a3b64054925b97b0f/basalt"
BIN_SHA = "a47d58bbc9809a7a7ae15f059e13b695d5f1ec0420c3652a3b64054925b97b0f"
MODEL = "/scratch/models/jesdga--Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt"
DFLASH2 = "/data/hf/RadixArk--Qwen4-35B-A3B-Dflash2"
PROFILE = "/scratch/src/basalt-rc2-unified/data/profiles/qwen4exp-40x256.prof"
FIXTURES = Path("/scratch/work/lane1-pro6000/fixtures")

ENV = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0")
CTX = 8192
GEN = 128
WORKLOADS = ("code", "prose", "structured")
BASE_EXP = "a3b_down_stream_min=65,df2_max_t=8"
ARMS = {
    "A_rc2_direct": ("direct", BASE_EXP),
    "B_rc2_ram": ("ram", BASE_EXP),
    "C_rc2_ram_busy16": ("ram", f"{BASE_EXP},df2_busy_slots=16"),
    "D_rc2_ram_t40_busy16": ("ram", "a3b_down_stream_min=65,df2_max_t=40,df2_busy_slots=16"),
}
CONCURRENCIES = (1, 4, 8, 16, 32)
PLE_RE = re.compile(r"(?i)(ple|mlock|memlock|hugepage|thp|madvise)")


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
    """NVML is unavailable (driver userland 580.196 vs kernel module 580.178 mismatch), so wait on
    any basalt engine process instead of nvidia-smi compute-apps."""
    out = ""
    for _ in range(240):
        r = subprocess.run(["pgrep", "-f", "cas/.*/basalt --serve"], capture_output=True, text=True)
        out = r.stdout.strip()
        if not out:
            return
        time.sleep(0.5)
    raise RuntimeError(f"GPU 0 busy: {out}")


def make_8k_prompt(tag: str, slot: int, wl: str) -> str:
    raw = (FIXTURES / f"{CTX}-{wl}.ids").read_text().strip().split(",")
    assert len(raw) == CTX, f"Fixture {wl} length {len(raw)} != {CTX}"
    prompt = list(raw)
    nonce = f"item260-parity:{tag}:{wl}:{slot}"
    prompt[20] = str(1000 + int(hashlib.sha256(nonce.encode()).hexdigest()[:8], 16) % 50000)
    prompt[21] = str(1000 + slot)
    return ",".join(prompt)


def build_cmd(ple_io: str, max_running: int, spec_mode: str, exp: str):
    cmd = [
        BIN, "--serve", "--model", MODEL, "--max-context", "8704",
        "--max-running", str(max_running), "--kv", "int8", "--ple-io", ple_io,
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


def run_cell(arm: str, c: int, mode: str):
    ple_io, exp = ARMS[arm]
    folder = OUT / mode / f"c{c}" / arm
    if (folder / "ids.json").exists() and (folder / "meta.json").exists():
        print(f"  [reuse] {mode} c={c} {arm}", flush=True)
        return json.loads((folder / "ids.json").read_text()), json.loads((folder / "meta.json").read_text())
    wait_gpu_idle()
    folder.mkdir(parents=True, exist_ok=True)
    cmd = build_cmd(ple_io, c, mode, exp)
    write_json(folder / "command.json", cmd)
    t0 = time.monotonic()
    ids = []
    per_prompt_drafts = None
    load_s = None
    with (folder / "engine.log").open("w") as stderr, (folder / "wire.log").open("w", buffering=1) as wire:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=stderr, text=True, env=ENV, bufsize=1)

        def read():
            line = proc.stdout.readline()
            if not line or line.startswith(("ERR", "BWAIT")):
                raise RuntimeError(f"{folder}: {line.strip() or 'engine exited'}")
            wire.write(line)
            return line.split()

        rss_ready_kib = None
        try:
            while read()[:1] != ["READY"]:
                pass
            load_s = round(time.monotonic() - t0, 2)
            try:
                for ln in Path(f"/proc/{proc.pid}/status").read_text().splitlines():
                    if ln.startswith(("VmRSS", "RssAnon", "VmLck")):
                        k, v = ln.split(":", 1)
                        rss_ready_kib = rss_ready_kib or {}
                        rss_ready_kib[k] = int(v.split()[0])
                ahp = 0
                for ln in Path(f"/proc/{proc.pid}/smaps_rollup").read_text().splitlines():
                    if ln.startswith("AnonHugePages"):
                        ahp = int(ln.split()[1])
                rss_ready_kib["AnonHugePages"] = ahp
            except OSError:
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
        "load_s": load_s,
        "ple_io": ple_io,
        "exp": exp,
        "resident_experts": "10240/10240 (0 spill)",
        "proc_status_at_ready_kib": rss_ready_kib,
        "ple_log_lines": [ln for ln in log.splitlines() if PLE_RE.search(ln)][:40],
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
    assert sha256_file(BIN) == BIN_SHA, "BIN sha mismatch"
    results = {"bin_sha256": BIN_SHA, "ctx": CTX, "gen": GEN,
               "arms": {k: {"ple_io": v[0], "exp": v[1]} for k, v in ARMS.items()}, "cells": {},
               "B_rc2_ram_vs_A": {"equal": 0, "total": 0}, "C_rc2_ram_busy16_vs_A": {"equal": 0, "total": 0},
               "D_rc2_ram_t40_busy16_vs_A": {"equal": 0, "total": 0}, "all_pass": True, "token_mismatch_cells": []}
    for mode in ("plain", "df2"):
        for c in CONCURRENCIES:
            arms = ["A_rc2_direct", "B_rc2_ram", "C_rc2_ram_busy16"] + (["D_rc2_ram_t40_busy16"] if mode == "df2" else [])
            got = {a: run_cell(a, c, mode) for a in arms}
            a_ids, a_m = got["A_rc2_direct"]
            cell = {"mode": mode, "c": c, "rounds": len(rounds_for(c))}
            msg = []
            for a in arms:
                cell[a] = got[a][1]
            for a in arms[1:]:
                ids, m = got[a]
                cmp = compare_ids(a_ids, ids)
                dx = (a_m["drafts_accepted"], a_m["drafts_proposed"]) == (m["drafts_accepted"], m["drafts_proposed"])
                cell[f"{a}_vs_A"] = cmp
                cell[f"{a}_drafts_exact"] = dx
                results[f"{a}_vs_A"]["equal"] += cmp["equal"]
                results[f"{a}_vs_A"]["total"] += cmp["total"]
                msg.append(f"{a.split('_')[0]} {cmp['equal']}/{cmp['total']} match={cmp['all_match']} drafts={m['drafts_accepted']}/{m['drafts_proposed']} exact={dx}")
                if not cmp["all_match"]:
                    results["all_pass"] = False
                    results["token_mismatch_cells"].append(f"{a} {mode}_c{c}")
                if a == "B_rc2_ram" and not dx:
                    results["all_pass"] = False
                    results["token_mismatch_cells"].append(f"{a} {mode}_c{c} drafts")
            results["cells"][f"{mode}_c{c}"] = cell
            print(f"[PARITY {mode:5s} c={c:2d}] A drafts={a_m['drafts_accepted']}/{a_m['drafts_proposed']} | " + " | ".join(msg)
                  + " | load " + "/".join(str(got[a][1]["load_s"]) for a in arms) + "s", flush=True)
            write_json(OUT / "summary.json", results)
            if not results["all_pass"]:
                results["fail"] = results["token_mismatch_cells"][-1]
                write_json(OUT / "summary.json", results)
                print("PARITY FAIL — stopping (fail fast)", flush=True)
                sys.exit(1)
    write_json(OUT / "summary.json", results)
    print("EXACT PARITY ALL PASS: " + ", ".join(f"{k} {results[k]['equal']}/{results[k]['total']}" for k in
          ("B_rc2_ram_vs_A", "C_rc2_ram_busy16_vs_A", "D_rc2_ram_t40_busy16_vs_A")), flush=True)


if __name__ == "__main__":
    main()
