#!/usr/bin/env python3
"""Internal run exact greedy parity for fast_gate.py --tier 1 --quality-mode exact --parity-first.

Usage: parity_exact273.py <spec0|spec8>

Compares under identical canonical GB10 RC2 flags:
  A (rc2):  private lab engine @ 6278d542 (CAS 717907b3)
  B (cand): private lab engine @ 23f161be (RC2 + default-on q80p_center_seed + batch_vhead_screen)
  Neutral:  23f161be with --exp ...,q80p_center_seed=0,batch_vhead_screen=0 vs RC2 6278d542 at c=8

Cells (128 greedy tokens/stream, fresh process per cell under memguard 2.5/4s/1.0):
  1. c=1 fresh per prompt (conv, struct, prose) = 384 tok/mode
  2. c=4 simultaneous cold BGEN = 512 tok/mode
  3. c=8 simultaneous cold BGEN = 1,024 tok/mode
  Total fast_gate stream per mode: 1,920 tok (3,840 tok across spec0+spec8).
  Plus neutral opt-out cross-check at c=8: 1,024 tok/mode (2,048 tok across spec0+spec8).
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
CAND_BIN = str((I / "bin/cand/basalt").resolve())
BASE_BIN = str((I / "bin/base/basalt").resolve())
MODEL = str(Path.home() / "models/Qwen4-35B-A3B-NVFP4.basalt")
DF2 = str(Path.home() / "models/RadixArk--Qwen4-35B-A3B-Dflash2")
PROF = str(I / "src/data/profiles/qwen4exp-40x256.prof")
FIX_DIR = I / "src/data/bench"
EXP_RC2 = "a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40"
EXP_OFF = EXP_RC2 + ",q80p_center_seed=0,batch_vhead_screen=0"
PROMPTS = ("conv", "struct", "prose")
TOKENS = 128
CONCS = (4, 8)


def load_fixture(name: str) -> str:
    lines = [ln.strip() for ln in (FIX_DIR / f"{name}.ids").read_text().splitlines() if ln.strip()]
    toks = [t.strip() for ln in lines for t in ln.split(",") if t.strip()]
    return ",".join(toks)


def common_flags(mode: str, max_running: int, exp_str: str) -> list[str]:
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
        "--exp", exp_str,
    ]
    if mode == "spec0":
        flags += ["--spec", "0"]
    else:
        flags += ["--spec", "8", "--dflash2", DF2]
    return flags


def run_serve_session(
    name: str, bin_path: str, mode: str, max_running: int, exp_str: str, commands: list[str], log_dir: Path
) -> tuple[list[dict[int, list[int]]], list[list[int]], dict]:
    log_dir.mkdir(parents=True, exist_ok=True)
    err_path = log_dir / f"{name}.err"
    err_fh = open(err_path, "w")
    proc = subprocess.Popen(
        [bin_path, *common_flags(mode, max_running, exp_str)],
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
    meta = {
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
    ref_tokens: list[int] = []
    cand_tokens: list[int] = []
    details: dict = {
        "mode": mode,
        "base_binary": BASE_BIN,
        "cand_binary": CAND_BIN,
        "exp_rc2": EXP_RC2,
        "exp_off": EXP_OFF,
        "cells": {},
        "neutral_optout_vs_rc2_c8": {},
    }

    # 1. c=1 fresh per prompt (RC2 6278d542 vs cand 23f161be)
    c1_diffs = {}
    c1_matched = 0
    c1_base_meta = {}
    c1_cand_meta = {}
    for p in PROMPTS:
        _, gb, mb = run_serve_session(
            f"p_{mode}_rc2_c1_{p}", BASE_BIN, mode, 1, EXP_RC2,
            [f"GEN {TOKENS} temperature=0 {fix[p]}"], out_dir / "logs",
        )
        _, gc, mc = run_serve_session(
            f"p_{mode}_cand_c1_{p}", CAND_BIN, mode, 1, EXP_RC2,
            [f"GEN {TOKENS} temperature=0 {fix[p]}"], out_dir / "logs",
        )
        c1_base_meta[p] = mb
        c1_cand_meta[p] = mc
        ref_tokens.extend(gb[0])
        cand_tokens.extend(gc[0])
        d = first_diff(gb[0], gc[0])
        if d is None:
            c1_matched += len(gb[0])
        else:
            c1_diffs[p] = d
    details["cells"]["c1"] = {
        "streams": len(PROMPTS),
        "tokens": len(PROMPTS) * TOKENS,
        "matched_tokens": c1_matched,
        "exact": len(c1_diffs) == 0,
        "diffs": c1_diffs,
        "base_meta": c1_base_meta,
        "cand_meta": c1_cand_meta,
    }

    # 2. c=4, c=8 simultaneous cold BGEN (RC2 6278d542 vs cand 23f161be)
    c8_base_rows = None
    for c in CONCS:
        b_lines = [f"{s}:{TOKENS}:{fix[PROMPTS[s % 3]]}" for s in range(c)]
        round_cmd = f"BGEN_ROUND {c} " + " || ".join(b_lines)
        bg_base, _, mb = run_serve_session(
            f"p_{mode}_rc2_c{c}", BASE_BIN, mode, c, EXP_RC2, [round_cmd], out_dir / "logs"
        )
        bg_cand, _, mc = run_serve_session(
            f"p_{mode}_cand_c{c}", CAND_BIN, mode, c, EXP_RC2, [round_cmd], out_dir / "logs"
        )
        rb, rc_rows = bg_base[0], bg_cand[0]
        if c == 8:
            c8_base_rows = rb
        diffs = {}
        matched = 0
        for s in range(c):
            ref_tokens.extend(rb[s])
            cand_tokens.extend(rc_rows[s])
            d = first_diff(rb[s], rc_rows[s])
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
            "base_meta": mb,
            "cand_meta": mc,
        }

    # 3. Neutral opt-out cross-check: 23f161be with flags OFF vs RC2 6278d542 at c=8
    b_lines_8 = [f"{s}:{TOKENS}:{fix[PROMPTS[s % 3]]}" for s in range(8)]
    round_cmd_8 = "BGEN_ROUND 8 " + " || ".join(b_lines_8)
    bg_off, _, moff = run_serve_session(
        f"p_{mode}_cand_optout_c8", CAND_BIN, mode, 8, EXP_OFF, [round_cmd_8], out_dir / "logs"
    )
    roff = bg_off[0]
    off_diffs = {}
    off_matched = 0
    for s in range(8):
        d = first_diff(c8_base_rows[s], roff[s])
        if d is None:
            off_matched += len(c8_base_rows[s])
        else:
            off_diffs[f"slot_{s}"] = d
    details["neutral_optout_vs_rc2_c8"] = {
        "streams": 8,
        "tokens": 8 * TOKENS,
        "matched_tokens": off_matched,
        "exact": len(off_diffs) == 0,
        "diffs": off_diffs,
        "optout_meta": moff,
    }

    payload = {
        "mode": mode,
        "token_ids": cand_tokens,
        "reference_token_ids": ref_tokens,
        "total_tokens": len(cand_tokens),
        "matched_tokens": sum(1 for a, b in zip(ref_tokens, cand_tokens) if a == b),
        "exact_match": cand_tokens == ref_tokens,
        "neutral_optout_vs_rc2_c8_exact": len(off_diffs) == 0,
        "details": details,
    }
    cache_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
