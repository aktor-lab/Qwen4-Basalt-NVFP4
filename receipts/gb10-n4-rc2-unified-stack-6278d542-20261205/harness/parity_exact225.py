#!/usr/bin/env python3
"""Item #225 exact greedy parity + live slot-0 repro for fast_gate.py --tier 1 --quality-mode exact --parity-first.

Usage: parity_exact225.py <spec0|spec8>

Checks:
  1. c=1 exact parity (conv, struct, prose, 128 tok each):
     - Base 4e74c440 run FRESH per prompt (clean uncorrupted oracle, avoiding 4e74c440 solo ple_prev leak).
     - Cand 6278d542 run SEQUENTIALLY in one process (conv, struct, prose, conv, struct):
       verifies both exact match vs clean 4e74c440 AND zero-slot repeat identity (conv==conv2, struct==struct2).
     - Also runs Base 4e74c440 sequentially (conv, struct, prose) to document whether 4e74c440 leaks solo ple_prev.
  2. Simultaneous cold BGEN exact parity at c=4, 8, 16, 32 (128 tok/slot, fresh cold server per c):
     - Compares every slot's 128 token IDs: 6278d542 vs 4e74c440.
     - Total combined stream per mode: (3 + 4 + 8 + 16 + 32) * 128 = 8,064 token IDs (16,128 across spec0+spec8).
  3. Live slot-0 deferred-commit repro (w1 8K solo -> w8 batch in one --max-running 8 server):
     - Reproduces 4e74c440 slot-0 corruption and verifies 6278d542 matches clean cold c=8 1,024/1,024 bit-exact.

Outputs fast_gate.py JSON payload {"token_ids": [...], "reference_token_ids": [...], ...} to stdout.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

I = Path.home() / "item225"
BASE_BIN = str(I / "bin/base/basalt")
CAND_BIN = str(I / "bin/cand/basalt")
MODEL = str(Path.home() / "models/Qwen4-35B-A3B-NVFP4.basalt")
DF2 = str(Path.home() / "models/RadixArk--Qwen4-35B-A3B-Dflash2")
PROF = str(I / "src/data/profiles/qwen4exp-40x256.prof")
FIX_DIR = I / "src/data/bench"
GUARD = str(I / "h/guarded225.sh")
EXP = "a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40"
PROMPTS = ("conv", "struct", "prose")
TOKENS = 128
CONCS = (4, 8, 16, 32)


def load_fixture(name: str, max_len: int | None = None) -> str:
    lines = [ln.strip() for ln in (FIX_DIR / f"{name}.ids").read_text().splitlines() if ln.strip()]
    toks = [t.strip() for ln in lines for t in ln.split(",") if t.strip()]
    if max_len is not None:
        toks = toks[:max_len]
    return ",".join(toks)


def common_flags(mode: str, max_running: int) -> list[str]:
    flags = [
        "--serve",
        "--model", MODEL,
        "--kv", "int8",
        "--ple-io", "mapped",
        "--prompt-cache", "0",
        "--deterministic-parity",
        "--max-running", str(max_running),
        "--max-context", "8848",
        "--expert-cache", "10240",
        "--expert-profile", PROF,
        "--adapt-swaps", "0",
        "--peer-adapt-swaps", "0",
        "--suffix-draft", "0",
        "--exp", EXP,
    ]
    if mode == "spec0":
        flags += ["--spec", "0"]
    else:
        flags += ["--spec", "8", "--dflash2", DF2]
    return flags


def run_serve_session(name: str, bin_path: str, mode: str, max_running: int, commands: list[str], log_dir: Path) -> tuple[dict[int, list[int]], list[list[int]], dict]:
    """Run commands in a memguard-wrapped --serve session.
    Supports GEN (sequential) and BGEN (batched rounds).
    Returns (bgen_by_round_slot, gen_list, meta).
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    err_path = log_dir / f"{name}.err"
    cmd = ["bash", GUARD, name, bin_path, *common_flags(mode, max_running)]
    # Start under guarded wrapper with piped stdin/stdout via setsid?
    # Note: guarded225.sh waits on background pid, so piping directly to bin_path while starting memguard on its pid is cleaner!
    proc = subprocess.Popen(
        [bin_path, *common_flags(mode, max_running)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=open(err_path, "w"),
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
    drafts_acc = 0
    drafts_off = 0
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
                # Format: BGEN_ROUND <n_slots> <slot>:<max_new>:<ids> || ...
                _, rest = c.split(" ", 1)
                n_str, jobs_blob = rest.split(" ", 1)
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
                    elif f[0] == "ERR" or f[0] == "BERR":
                        raise RuntimeError(f"{name}: {line.strip()}")
                bgens.append(toks)
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.wait(timeout=120)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        subprocess.run(
            ["bash", str(I / "qwen4/fleet/memguard.sh"), "stop", str(guard_pid)],
            check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    err_txt = err_path.read_text(errors="replace")
    import re
    for m in re.finditer(r"drafts:\s*(\d+)/(\d+)", err_txt):
        drafts_acc += int(m.group(1))
        drafts_off += int(m.group(2))
    # Also try [dflash2] accepted lines if present
    meta = {"drafts_acc": drafts_acc, "drafts_off": drafts_off, "rc": proc.returncode}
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
    fix_8k = load_fixture("prefill", 8192)

    ref_tokens: list[int] = []
    cand_tokens: list[int] = []
    details: dict = {"mode": mode, "cells": {}, "slot0_w1_w8": {}, "solo_repeat": {}}

    # 1. c=1: Base fresh per prompt (clean oracle) vs Cand sequential (5 prompts incl. repeat)
    base_c1_fresh: dict[str, list[int]] = {}
    for p in PROMPTS:
        _, g, meta = run_serve_session(
            f"p_{mode}_base_c1_fresh_{p}", BASE_BIN, mode, 1,
            [f"GEN {TOKENS} temperature=0 {fix[p]}"], out_dir / "logs",
        )
        base_c1_fresh[p] = g[0]

    seq_prompts = ["conv", "struct", "prose", "conv", "struct"]
    _, cand_c1_seq, cand_c1_meta = run_serve_session(
        f"p_{mode}_cand_c1_seq", CAND_BIN, mode, 1,
        [f"GEN {TOKENS} temperature=0 {fix[p]}" for p in seq_prompts], out_dir / "logs",
    )
    _, base_c1_seq, base_c1_meta = run_serve_session(
        f"p_{mode}_base_c1_seq", BASE_BIN, mode, 1,
        [f"GEN {TOKENS} temperature=0 {fix[p]}" for p in PROMPTS], out_dir / "logs",
    )

    c1_diffs = {}
    for idx, p in enumerate(PROMPTS):
        ref_tokens.extend(base_c1_fresh[p])
        cand_tokens.extend(cand_c1_seq[idx])
        d = first_diff(base_c1_fresh[p], cand_c1_seq[idx])
        if d is not None:
            c1_diffs[p] = d
    details["cells"]["c1"] = {
        "streams": 3,
        "tokens": 3 * TOKENS,
        "exact": len(c1_diffs) == 0,
        "diffs": c1_diffs,
        "base_seq_vs_fresh_diffs": {
            p: first_diff(base_c1_fresh[p], base_c1_seq[i])
            for i, p in enumerate(PROMPTS)
            if first_diff(base_c1_fresh[p], base_c1_seq[i]) is not None
        },
        "cand_meta": cand_c1_meta,
    }
    details["solo_repeat"] = {
        "conv_repeat_exact": cand_c1_seq[0] == cand_c1_seq[3],
        "struct_repeat_exact": cand_c1_seq[1] == cand_c1_seq[4],
        "tokens": 2 * TOKENS,
    }
    # Include zero-slot repeat tokens in fast_gate check too!
    ref_tokens.extend(base_c1_fresh["conv"])
    cand_tokens.extend(cand_c1_seq[3])
    ref_tokens.extend(base_c1_fresh["struct"])
    cand_tokens.extend(cand_c1_seq[4])

    # 2. c=4, 8, 16, 32 simultaneous cold BGEN
    cold_c8_base = None
    cold_c8_cand = None
    for c in CONCS:
        b_lines = [f"{s}:{TOKENS}:{fix[PROMPTS[s % 3]]}" for s in range(c)]
        round_cmd = f"BGEN_ROUND {c} " + " || ".join(b_lines)
        bg_base, _, m_base = run_serve_session(f"p_{mode}_base_c{c}", BASE_BIN, mode, c, [round_cmd], out_dir / "logs")
        bg_cand, _, m_cand = run_serve_session(f"p_{mode}_cand_c{c}", CAND_BIN, mode, c, [round_cmd], out_dir / "logs")
        rb, rc = bg_base[0], bg_cand[0]
        if c == 8:
            cold_c8_base = rb
            cold_c8_cand = rc
        diffs = {}
        matched = 0
        for s in range(c):
            ref_tokens.extend(rb[s])
            cand_tokens.extend(rc[s])
            d = first_diff(rb[s], rc[s])
            if d is None:
                matched += len(rb[s])
            else:
                diffs[f"slot_{s}"] = d
        details["cells"][f"c{c}"] = {
            "streams": c,
            "tokens": c * TOKENS,
            "matched_tokens": matched,
            "exact": len(diffs) == 0,
            "diffs": diffs,
            "base_meta": m_base,
            "cand_meta": m_cand,
        }

    # 3. Live slot-0 deferred-commit repro (w1 8K solo -> w8 batch in one --max-running 8 server)
    w1_cmd = f"BGEN_ROUND 1 0:{TOKENS}:{fix_8k}"
    w8_lines = [f"{s}:{TOKENS}:{fix[PROMPTS[s % 3]]}" for s in range(8)]
    w8_cmd = "BGEN_ROUND 8 " + " || ".join(w8_lines)
    bg_base_repro, _, _ = run_serve_session(f"p_{mode}_base_w1w8", BASE_BIN, mode, 8, [w1_cmd, w8_cmd], out_dir / "logs")
    bg_cand_repro, _, _ = run_serve_session(f"p_{mode}_cand_w1w8", CAND_BIN, mode, 8, [w1_cmd, w8_cmd], out_dir / "logs")
    base_after_solo = bg_base_repro[1]
    cand_after_solo = bg_cand_repro[1]
    base_s0_diff = first_diff(cold_c8_base[0], base_after_solo[0])
    cand_all_diffs = {
        f"slot_{s}": first_diff(cold_c8_cand[s], cand_after_solo[s])
        for s in range(8)
        if first_diff(cold_c8_cand[s], cand_after_solo[s]) is not None
    }
    details["slot0_w1_w8"] = {
        "base_slot0_first_diff": base_s0_diff,
        "base_slot0_corrupted": base_s0_diff is not None,
        "cand_all_8_slots_exact_vs_cold_c8": len(cand_all_diffs) == 0,
        "cand_diffs": cand_all_diffs,
        "tokens_checked": 8 * TOKENS,
    }
    # Also fold w1->w8 candidate all-8 slots vs cold_c8_base into fast_gate token stream!
    for s in range(8):
        ref_tokens.extend(cold_c8_base[s])
        cand_tokens.extend(cand_after_solo[s])

    payload = {
        "mode": mode,
        "token_ids": cand_tokens,
        "reference_token_ids": ref_tokens,
        "total_tokens": len(cand_tokens),
        "exact_match": cand_tokens == ref_tokens,
        "details": details,
    }
    cache_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
