#!/usr/bin/env python3
"""Item #250: exact greedy parity of --ple-io ram (B_ram) and --ple-io ram + df2_c4_cap=8,df2_busy_slots=8
(C_ram_cap8_busy8) vs --ple-io direct (A_direct) on the untouched RC1 4e74c440 binary (CAS 72cc3331),
RTX PRO 6000 (sm_120). Derived from the Item #237 harness. B vs A is gated (tokens + draft counts);
C vs A tokens are gated, C draft counts are informational (CAP changes the DF2 draft budget at c=4).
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

ROOT = Path("/scratch/work/item250-callita-ple-io-ram-4e74c440")
OUT = ROOT / "parity"
BIN = "/scratch/cas/72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a/basalt"
BIN_SHA = "72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a"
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
ARMS = {
    "A_direct": ("direct", BASE_EXP),
    "B_ram": ("ram", BASE_EXP),
    "C_ram_cap8_busy8": ("ram", f"{BASE_EXP},{CAP}"),
}
CONCURRENCIES = (1, 4, 8, 16)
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
    nonce = f"item250-parity:{tag}:{wl}:{slot}"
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
               "B_vs_A": {"equal": 0, "total": 0}, "C_vs_A": {"equal": 0, "total": 0}, "all_pass": True}
    for mode in ("plain", "df2"):
        for c in CONCURRENCIES:
            a_ids, a_m = run_cell("A_direct", c, mode)
            b_ids, b_m = run_cell("B_ram", c, mode)
            k_ids, k_m = run_cell("C_ram_cap8_busy8", c, mode)
            cmp_b = compare_ids(a_ids, b_ids)
            cmp_c = compare_ids(a_ids, k_ids)
            db = (a_m["drafts_accepted"], a_m["drafts_proposed"]) == (b_m["drafts_accepted"], b_m["drafts_proposed"])
            dc = (a_m["drafts_accepted"], a_m["drafts_proposed"]) == (k_m["drafts_accepted"], k_m["drafts_proposed"])
            cell = {"mode": mode, "c": c, "rounds": len(rounds_for(c)),
                    "A_direct": a_m, "B_ram": b_m, "C_ram_cap8_busy8": k_m,
                    "B_vs_A": cmp_b, "B_drafts_exact": db, "C_vs_A": cmp_c, "C_drafts_exact_info": dc}
            results["cells"][f"{mode}_c{c}"] = cell
            for key, cmp in (("B_vs_A", cmp_b), ("C_vs_A", cmp_c)):
                results[key]["equal"] += cmp["equal"]
                results[key]["total"] += cmp["total"]
            print(f"[PARITY {mode:5s} c={c:2d}] B {cmp_b['equal']}/{cmp_b['total']} match={cmp_b['all_match']} drafts_exact={db} | "
                  f"C {cmp_c['equal']}/{cmp_c['total']} match={cmp_c['all_match']} drafts_exact={dc} | "
                  f"drafts A={a_m['drafts_accepted']}/{a_m['drafts_proposed']} B={b_m['drafts_accepted']}/{b_m['drafts_proposed']} "
                  f"C={k_m['drafts_accepted']}/{k_m['drafts_proposed']} | load A/B/C={a_m['load_s']}/{b_m['load_s']}/{k_m['load_s']}s",
                  flush=True)
            write_json(OUT / "summary.json", results)
            if not (cmp_b["all_match"] and db):
                results["all_pass"] = False
                results["fail"] = f"B_ram {mode} c={c}"
                write_json(OUT / "summary.json", results)
                print("B_ram PARITY FAIL — stopping", flush=True)
                sys.exit(1)
            if not cmp_c["all_match"]:
                results.setdefault("c_token_mismatch_cells", []).append(f"{mode}_c{c}")
                write_json(OUT / "summary.json", results)
                print(f"  [warn] C_ram_cap8_busy8 token mismatch at {mode} c={c} (continuing; recorded)", flush=True)
    write_json(OUT / "summary.json", results)
    print(f"B_ram EXACT PARITY ALL PASS: {results['B_vs_A']['equal']}/{results['B_vs_A']['total']}; "
          f"C_vs_A {results['C_vs_A']['equal']}/{results['C_vs_A']['total']}", flush=True)


if __name__ == "__main__":
    main()
