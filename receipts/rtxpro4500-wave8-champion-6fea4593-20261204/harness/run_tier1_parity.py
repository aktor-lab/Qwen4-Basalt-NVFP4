#!/usr/bin/env python3
"""Tier-1 exact greedy token-ID parity for Item #72 (6fea459319 vs 6bd4e41480) on RTX PRO 4500.
Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

WORKDIR = Path("/work/qwen4-basalt/item72-6fea4593")
MODEL = "/work/qwen4-basalt/Qwen4-35B-A3B-NVFP4.basalt"
PROFILE = "/work/qwen4-basalt/qwen4exp-40x256.prof"
DFLASH2 = "/work/qwen4-basalt/dflash2"
OUT_ROOT = WORKDIR / "parity"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

FIXTURES = {
    "conv": Path("/work/qwen4-basalt/basalt-src/data/bench/conv.ids").read_text().strip(),
    "struct": Path("/work/qwen4-basalt/basalt-src/data/bench/struct.ids").read_text().strip(),
    "prose": Path("/work/qwen4-basalt/basalt-src/data/bench/prose.ids").read_text().strip(),
    "code": Path("/work/qwen4-basalt/cache/code.ids").read_text().strip(),
}

BINARIES = {
    "cand_6fea4593": str(WORKDIR / "bin/basalt-cand-6fea4593"),
    "ref_6bd4e414": str(WORKDIR / "bin/basalt-ref-6bd4e414"),
}

MODES = ["spec0", "dflash2_ext", "mtp"]
CONCS = [1, 2, 8]
GEN_TOKENS = 128

def build_cmd(bin_path: str, mode: str, conc: int) -> list[str]:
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
        "--exp", "a3b_down_stream_min=65,q80p_2048=1,df2_max_t=8",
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
    else:
        cmd += ["--max-running", str(conc)]
    return cmd

def run_cell(tag: str, bin_path: str, mode: str, conc: int) -> dict:
    cell_dir = OUT_ROOT / f"{tag}_{mode}_c{conc}"
    rows_path = cell_dir / "rows.json"
    if rows_path.exists():
        print(f"[reuse] {cell_dir.name}", flush=True)
        return json.loads(rows_path.read_text())

    cell_dir.mkdir(parents=True, exist_ok=True)
    cmd = build_cmd(bin_path, mode, conc)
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

        if conc == 1:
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
            if conc == 2:
                names = ["conv", "struct"]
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
    summary = {"passed": True, "cells": []}
    for mode in MODES:
        for conc in CONCS:
            cand_rows = run_cell("cand_6fea4593", BINARIES["cand_6fea4593"], mode, conc)
            for base_tag in ["ref_6bd4e414"]:
                ref_rows = run_cell(base_tag, BINARIES[base_tag], mode, conc)
                cmp_res = compare(cand_rows, ref_rows)
                entry = {
                    "mode": mode,
                    "conc": conc,
                    "baseline": base_tag,
                    **cmp_res,
                }
                summary["cells"].append(entry)
                print(
                    f"PARITY mode={mode} c={conc} vs {base_tag}: "
                    f"{cmp_res['matched']}/{cmp_res['total']} exact={cmp_res['exact_match']}",
                    flush=True,
                )
                if not cmp_res["exact_match"]:
                    summary["passed"] = False
                    (OUT_ROOT / "parity_summary.json").write_text(json.dumps(summary, indent=2))
                    print(f"STOPPING IMMEDIATELY ON PARITY FAILURE: {entry}", flush=True)
                    sys.exit(1)
    (OUT_ROOT / "parity_summary.json").write_text(json.dumps(summary, indent=2))
    print("ALL TIER-1 PARITY CHECKS PASSED!", flush=True)

if __name__ == "__main__":
    main()
