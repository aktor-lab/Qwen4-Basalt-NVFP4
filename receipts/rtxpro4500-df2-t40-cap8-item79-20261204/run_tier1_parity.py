#!/usr/bin/env python3
"""Tier-1 exact greedy token-ID parity for Item #79 (6fea459319: df2_max_t=40,df2_c4_cap=8,df2_c8_cap=8,df2_solo_policy=0 vs --spec 0 oracle and vs df2_max_t=8 baseline) on RTX PRO 4500.
Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

WORKDIR = Path("<WORK_DIR>/qwen4-basalt/item79-df2t40cap8")
MODEL = "<WORK_DIR>/qwen4-basalt/Qwen4-35B-A3B-NVFP4.basalt"
PROFILE = "<WORK_DIR>/qwen4-basalt/qwen4exp-40x256.prof"
DFLASH2 = "<WORK_DIR>/qwen4-basalt/dflash2"
OUT_ROOT = WORKDIR / "parity"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

FIXTURES = {
    "conv": Path("<WORK_DIR>/qwen4-basalt/basalt-src/data/bench/conv.ids").read_text().strip(),
    "struct": Path("<WORK_DIR>/qwen4-basalt/basalt-src/data/bench/struct.ids").read_text().strip(),
    "prose": Path("<WORK_DIR>/qwen4-basalt/basalt-src/data/bench/prose.ids").read_text().strip(),
    "code": Path("<WORK_DIR>/qwen4-basalt/cache/code.ids").read_text().strip(),
}

BIN = str(WORKDIR / "bin/basalt-cand-6fea4593")
EXP_BASE = "a3b_down_stream_min=65,q80p_2048=1,df2_max_t=8,df2_solo_policy=0"
EXP_CAND = "a3b_down_stream_min=65,q80p_2048=1,df2_max_t=40,df2_c4_cap=8,df2_c8_cap=8,df2_solo_policy=0"
# tag -> (mode, exp)
ARMS = {
    "oracle_spec0": ("spec0", EXP_BASE),
    "base_t8": ("dflash2_ext", EXP_BASE),
    "cand_t40cap8": ("dflash2_ext", EXP_CAND),
}
CONCS = [int(x) for x in os.environ.get("CONCS", "1,4,8").split(",")]
GEN_TOKENS = 256
ORACLE_GATE = os.environ.get("ORACLE_GATE", "1") == "1"

def build_cmd(bin_path: str, mode: str, conc: int, exp: str) -> list[str]:
    cmd = [
        bin_path,
        "--serve",
        "--model", MODEL,
        "--max-context", "8192",
        "--kv", "int8",
        "--ple-io", "direct",
        "--expert-cache", "10240",
        "--expert-profile", PROFILE,
        "--resident-experts",
        "--adapt-swaps", "0",
        "--peer-adapt-swaps", "0",
        "--prompt-cache", "0",
        "--ram-reserve-mib", "4096",
        "--vram-reserve-mib", "1024",
        "--pool-workers", "4",
        "--prefill-cpu-share", "0",
        "--checkpoint-pool-mib", "0",
        "--eos-ids", "2147483647",
        "--exp", exp,
    ]
    if mode == "dflash2_ext":
        cmd += ["--spec", "8", "--drafter", "dflash2", "--dflash2", DFLASH2]
    elif mode == "mtp":
        cmd += ["--spec", "8", "--drafter", "mtp"]
    elif mode == "spec0":
        cmd += ["--spec", "0"]
    else:
        raise ValueError(mode)

    if conc == 1:
        cmd += ["--max-running", "1", "--deterministic-parity"]
    elif conc == 101:  # c=1 serving path without --deterministic-parity (exercises df2_max_t solo windows)
        cmd += ["--max-running", "8"]
    else:
        cmd += ["--max-running", str(conc)]
    return cmd

def run_cell(tag: str, bin_path: str, mode: str, conc: int, exp: str) -> dict:
    cell_dir = OUT_ROOT / f"{tag}_c{conc}"
    rows_path = cell_dir / "rows.json"
    if rows_path.exists():
        print(f"[reuse] {cell_dir.name}", flush=True)
        return json.loads(rows_path.read_text())

    cell_dir.mkdir(parents=True, exist_ok=True)
    cmd = build_cmd(bin_path, mode, conc, exp)
    (cell_dir / "cmd.json").write_text(json.dumps(cmd, indent=2))

    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=(cell_dir / "engine.log").open("w"),
        bufsize=1,
        text=True,
    )
    wire = (cell_dir / "wire.log").open("w", buffering=1)

    def read_line():
        s = proc.stdout.readline()
        if not s:
            rc = proc.poll()
            err_tail = (cell_dir / "engine.log").read_text()[-1000:]
            raise RuntimeError(f"engine exited rc={rc} in {cell_dir.name}:\n{err_tail}")
        wire.write(s)
        if s.startswith(("ERR", "BWAIT")):
            raise RuntimeError(f"engine error in {cell_dir.name}: {s.strip()}")
        return s.strip().split()

    def send(line_str: str):
        proc.stdin.write(line_str + "\n")
        proc.stdin.flush()

    rows = {}
    try:
        while read_line()[:1] != ["READY"]:
            pass
        eng_log = (cell_dir / "engine.log").read_text()
        if "expert cache 10240 slots," not in eng_log:
            raise RuntimeError(f"unexpected expert cache residency in {cell_dir.name}")

        if conc in (1, 101):
            for seq, name in enumerate(["conv", "struct", "prose", "code", "conv", "struct"]):
                st = time.monotonic()
                send(f"GEN {GEN_TOKENS} temperature=0 seed=42 {FIXTURES[name]}")
                ids = []
                while True:
                    t = read_line()
                    if t[:1] == ["T"]:
                        ids.extend(int(x) for x in t[1:])
                    elif t[:1] == ["DONE"]:
                        assert len(ids) == int(t[1]) == GEN_TOKENS, (name, len(ids), t)
                        rows[f"{seq}_{name}"] = {
                            "ids": ids,
                            "done": t,
                            "elapsed_s": round(time.monotonic() - st, 4),
                        }
                        break
        else:
            if conc == 4:
                names = ["conv", "struct", "prose", "code"]
            elif conc == 8:
                names = ["conv", "struct", "prose", "code", "conv", "struct", "prose", "code"]
            else:
                raise ValueError(conc)
            for rnd in range(2):
                st = time.monotonic()
                for i, name in enumerate(names):
                    hold = " more=1" if i < len(names) - 1 else ""
                    send(f"BGEN {i} {GEN_TOKENS} temperature=0 seed=42{hold} {FIXTURES[name]}")
                batch_rows = {i: {"name": f"{i}_{names[i]}", "ids": []} for i in range(len(names))}
                finished = set()
                first = []
                while len(finished) < len(names):
                    t = read_line()
                    if t[:1] == ["T"]:
                        first.extend(int(x) for x in t[1:])
                    elif t[:1] == ["BADM"]:
                        idx = int(t[1])
                        batch_rows[idx]["ids"].extend(first)
                        first = []
                    elif t[:1] == ["BT"]:
                        idx = int(t[1])
                        batch_rows[idx]["ids"].extend(int(x) for x in t[2:])
                    elif t[:1] == ["BDONE"]:
                        idx = int(t[1])
                        finished.add(idx)
                        batch_rows[idx]["done"] = t
                        assert len(batch_rows[idx]["ids"]) == int(t[2]) == GEN_TOKENS, (idx, len(batch_rows[idx]["ids"]), t)
                elapsed = round(time.monotonic() - st, 4)
                for i in range(len(names)):
                    key = f"r{rnd}_" + batch_rows[i]["name"]
                    rows[key] = {
                        "ids": batch_rows[i]["ids"],
                        "done": batch_rows[i]["done"],
                        "elapsed_s": elapsed,
                    }
        rows_path.write_text(json.dumps(rows, indent=2))
        print(f"[ok] {cell_dir.name} ({time.monotonic()-t0:.1f}s)", flush=True)
        return rows
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        wire.close()

def compare(cand_rows: dict, ref_rows: dict) -> dict:
    total = 0
    matched = 0
    mismatches = []
    for k in sorted(ref_rows.keys()):
        c_ids = cand_rows[k]["ids"]
        r_ids = ref_rows[k]["ids"]
        assert len(c_ids) == len(r_ids), (k, len(c_ids), len(r_ids))
        total += len(r_ids)
        first_diff = None
        for idx, (a, b) in enumerate(zip(c_ids, r_ids)):
            if a == b:
                matched += 1
            elif first_diff is None:
                first_diff = {"pos": idx, "cand": a, "ref": b}
        if first_diff is not None:
            mismatches.append({"fixture": k, **first_diff})
    return {
        "matched": matched,
        "total": total,
        "exact_match": matched == total,
        "mismatches": mismatches,
    }

def main():
    summary = {"passed": True, "binary": BIN, "exp_base": EXP_BASE, "exp_cand": EXP_CAND, "gen_tokens": GEN_TOKENS, "cells": []}
    for conc in CONCS:
        rows = {tag: run_cell(tag, BIN, mode, conc, exp) for tag, (mode, exp) in ARMS.items()}
        for a, b, gate in [("cand_t40cap8", "oracle_spec0", ORACLE_GATE), ("base_t8", "oracle_spec0", False), ("cand_t40cap8", "base_t8", True)]:
            r = compare(rows[a], rows[b])
            entry = {"conc": conc, "cand": a, "ref": b, "gate": gate, **r}
            summary["cells"].append(entry)
            print(f"PARITY c={conc} {a} vs {b}: {r['matched']}/{r['total']} exact={r['exact_match']} gate={gate}", flush=True)
            if gate and not r["exact_match"]:
                summary["passed"] = False
        (OUT_ROOT / os.environ.get("SUMMARY", "parity_summary.json")).write_text(json.dumps(summary, indent=2))
        if not summary["passed"]:
            print("STOPPING IMMEDIATELY ON PARITY FAILURE", flush=True)
            sys.exit(1)
    print("ALL TIER-1 PARITY CHECKS PASSED!", flush=True)

if __name__ == "__main__":
    main()
