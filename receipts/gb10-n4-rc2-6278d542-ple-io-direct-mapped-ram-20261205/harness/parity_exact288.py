#!/usr/bin/env python3
"""Internal run exact greedy parity across --ple-io direct (pread) / mapped / ram for
fast_gate.py --tier 1 --quality-mode exact --parity-first.

Usage: parity_exact288.py <spec0|spec8>

Single binary: Unified RC2 private lab engine @ 6278d542 (CAS 717907b3), zero code edits / compiles.
Reference = --ple-io direct (pread). Candidates = --ple-io mapped and --ple-io ram.
token_ids = mapped ++ ram; reference_token_ids = direct ++ direct.

Cells (128 greedy tokens/stream, fresh process per cell under memguard 2.5/4s/1.0):
  1. c=1 fresh per prompt (conv, struct, prose) = 384 tok/arm
  2. c=4 simultaneous cold BGEN = 512 tok/arm
  3. c=8 simultaneous cold BGEN = 1,024 tok/arm
  Per mode: 1,920 tok/arm; 3,840 candidate tok compared vs direct (7,680 across spec0+spec8).
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
from pathlib import Path

I = Path.home() / "run"
BIN = str((I / "bin/base/basalt").resolve())
MODEL = str(Path.home() / "models/Qwen4-35B-A3B-NVFP4.basalt")
DF2 = str(Path.home() / "models/RadixArk--Qwen4-35B-A3B-Dflash2")
PROF = str(I / "src/data/profiles/qwen4exp-40x256.prof")
FIX_DIR = I / "src/data/bench"
EXP_RC2 = "a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40"
PROMPTS = ("conv", "struct", "prose")
TOKENS = 128
CONCS = (4, 8)
ARMS = ("direct", "mapped", "ram")


def load_fixture(name: str) -> str:
    lines = [ln.strip() for ln in (FIX_DIR / f"{name}.ids").read_text().splitlines() if ln.strip()]
    toks = [t.strip() for ln in lines for t in ln.split(",") if t.strip()]
    return ",".join(toks)


def common_flags(mode: str, max_running: int, ple_io: str) -> list[str]:
    flags = [
        "--serve",
        "--model", MODEL,
        "--kv", "int8",
        "--ple-io", ple_io,
        "--prompt-cache", "0",
        "--deterministic-parity",
        "--max-running", str(max_running),
        "--max-context", "8848",
        "--expert-cache", "10240",
        "--expert-profile", PROF,
        "--adapt-swaps", "0",
        "--peer-adapt-swaps", "0",
        "--suffix-draft", "0",
        "--exp", EXP_RC2,
    ]
    if mode == "spec0":
        flags += ["--spec", "0"]
    else:
        flags += ["--spec", "8", "--dflash2", DF2]
    return flags


def run_serve_session(
    name: str, ple_io: str, mode: str, max_running: int, commands: list[str], log_dir: Path
) -> tuple[list[dict[int, list[int]]], list[list[int]], dict]:
    log_dir.mkdir(parents=True, exist_ok=True)
    err_path = log_dir / f"{name}.err"
    err_fh = open(err_path, "w")
    proc = subprocess.Popen(
        [BIN, *common_flags(mode, max_running, ple_io)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=err_fh,
        text=True,
        bufsize=1,
        start_new_session=True,
    )
    guard_log = I / "guard" / f"{name}.guard.log"
    guard_pid = I / "guard" / f"{name}.guard.pid"
    guard_log.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["bash", str(I / "qwen4/fleet/memguard.sh"), "start", f"pid:{proc.pid}", "2.5", str(guard_log), str(guard_pid), "4", "1.0"],
        check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    gens: list[list[int]] = []
    bgens: list[dict[int, list[int]]] = []
    try:
        for line in proc.stdout:
            if line.startswith("READY"):
                break
        else:
            raise RuntimeError(f"{name}: engine did not become READY (see {err_path})")

        for c in commands:
            if c.startswith("GEN "):
                proc.stdin.write(c + "\n")
                proc.stdin.flush()
                got: list[int] = []
                for line in proc.stdout:
                    if line.startswith("T "):
                        got.append(int(line.split()[1]))
                    elif line.startswith("DONE"):
                        break
                    elif line.startswith("ERR"):
                        raise RuntimeError(f"{name}: {line.strip()}")
                gens.append(got)
            elif c.startswith("BGEN_ROUND "):
                _, rest = c.split(" ", 1)
                _, jobs_blob = rest.split(" ", 1)
                jobs = []
                for item in jobs_blob.split(" || "):
                    s_str, mn_str, ids_str = item.split(":", 2)
                    jobs.append((int(s_str), int(mn_str), ids_str))
                toks: dict[int, list[int]] = {b: [] for b, _, _ in jobs}
                live: set[int] = set()
                pending_admit = [b for b, _, _ in jobs]
                for b, mn, ids_str in jobs:
                    proc.stdin.write(f"BGEN {b} {mn} {ids_str}\n")
                proc.stdin.flush()
                while pending_admit or live:
                    line = proc.stdout.readline()
                    if not line:
                        raise RuntimeError(f"{name}: EOF (pending_admit={pending_admit}, live={sorted(live)})")
                    f = line.split()
                    if not f:
                        continue
                    if f[0] == "T" and pending_admit:
                        toks[pending_admit[0]].append(int(f[1]))
                    elif f[0] == "BT":
                        toks[int(f[1])].extend(int(x) for x in f[2:])
                    elif f[0] == "BDONE":
                        live.discard(int(f[1]))
                    elif f[0] == "BADM":
                        b = int(f[1])
                        if pending_admit and pending_admit[0] == b:
                            pending_admit.pop(0)
                        elif b in pending_admit:
                            pending_admit.remove(b)
                        if f[2] != "0":
                            live.add(b)
                    elif f[0] in ("ERR", "BERR"):
                        raise RuntimeError(f"{name}: {line.strip()}")
                bgens.append(toks)
        try:
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
        except Exception:
            pass
        proc.wait(timeout=30)
    finally:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
        subprocess.run(
            ["bash", str(I / "qwen4/fleet/memguard.sh"), "stop", str(guard_pid)],
            check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        err_fh.close()

    err_txt = err_path.read_text(errors="replace")
    drafts_acc = 0
    drafts_off = 0
    for m in re.finditer(r"drafts:\s*(\d+)\s*/\s*(\d+)", err_txt):
        drafts_acc += int(m.group(1))
        drafts_off += int(m.group(2))
    q80p_ignored = "q80p_2048=1 ignored" in err_txt
    ple_lines = [ln.strip()[-160:] for ln in err_txt.splitlines() if "PLE" in ln][:4]
    meta = {
        "ple_io": ple_io,
        "ple_log": ple_lines,
        "drafts_acc": drafts_acc,
        "drafts_off": drafts_off,
        "q80p_ignored": q80p_ignored,
        "rc": proc.returncode,
    }
    return bgens, gens, meta


def first_diff(a: list[int], b: list[int]) -> int | None:
    if a == b:
        return None
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def main() -> int:
    mode = sys.argv[1]  # spec0 or spec8
    out_dir = I / "parity" / mode
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "summary.json"
    if cache_path.exists():
        print(cache_path.read_text())
        return 0

    fix = {p: load_fixture(p) for p in PROMPTS}
    toks: dict[str, list[int]] = {a: [] for a in ARMS}
    meta: dict[str, dict] = {a: {} for a in ARMS}
    cells: dict[str, dict] = {}

    # c=1 fresh per prompt
    c1 = {a: {} for a in ARMS}
    for p in PROMPTS:
        for arm in ARMS:
            _, g, m = run_serve_session(f"p_{mode}_{arm}_c1_{p}", arm, mode, 1,
                                        [f"GEN {TOKENS} temperature=0 {fix[p]}"], out_dir / "logs")
            c1[arm][p] = g[0]
            meta[arm][f"c1_{p}"] = m
            toks[arm].extend(g[0])
    cells["c1"] = {
        arm: {"tokens": sum(len(c1[arm][p]) for p in PROMPTS),
              "diffs_vs_direct": {p: first_diff(c1["direct"][p], c1[arm][p]) for p in PROMPTS
                                  if first_diff(c1["direct"][p], c1[arm][p]) is not None}}
        for arm in ARMS[1:]
    }

    # c=4, c=8 simultaneous cold BGEN
    for c in CONCS:
        b_lines = [f"{s}:{TOKENS}:{fix[PROMPTS[s % 3]]}" for s in range(c)]
        round_cmd = f"BGEN_ROUND {c} " + " || ".join(b_lines)
        rows = {}
        for arm in ARMS:
            bg, _, m = run_serve_session(f"p_{mode}_{arm}_c{c}", arm, mode, c, [round_cmd], out_dir / "logs")
            rows[arm] = bg[0]
            meta[arm][f"c{c}"] = m
            for s in range(c):
                toks[arm].extend(bg[0][s])
        cells[f"c{c}"] = {
            arm: {"tokens": sum(len(rows[arm][s]) for s in range(c)),
                  "diffs_vs_direct": {f"slot_{s}": first_diff(rows["direct"][s], rows[arm][s]) for s in range(c)
                                      if first_diff(rows["direct"][s], rows[arm][s]) is not None}}
            for arm in ARMS[1:]
        }

    per_arm = {}
    for arm in ARMS[1:]:
        per_arm[arm] = {
            "total_tokens": len(toks[arm]),
            "matched_tokens": sum(1 for x, y in zip(toks["direct"], toks[arm]) if x == y),
            "exact_match": toks[arm] == toks["direct"],
        }
    cand = toks["mapped"] + toks["ram"]
    ref = toks["direct"] + toks["direct"]
    payload = {
        "mode": mode,
        "token_ids": cand,
        "reference_token_ids": ref,
        "total_tokens": len(cand),
        "matched_tokens": sum(1 for x, y in zip(ref, cand) if x == y),
        "exact_match": cand == ref,
        "per_arm_vs_direct": per_arm,
        "direct_token_ids": toks["direct"],
        "details": {"binary": BIN, "exp_rc2": EXP_RC2, "cells": cells, "meta": meta},
    }
    cache_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
