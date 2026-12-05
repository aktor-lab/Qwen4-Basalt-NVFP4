#!/usr/bin/env python3
"""Item #192 (P0 Item #176) Arm B Part 2: Cold bracketed ABBA via bench/speed_receipt.py --profile iterate.
Baseline RC1 (4e74c440) vs Candidate (54714cdb) on RTX PRO 6000 Blackwell (96 GB, sm_120).
DECODE AND CONCURRENCY ONLY — prefill metrics omitted from summary.
Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import signal
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

MODEL_FILE = "/scratch/models/jesdga--Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt"
DF2_DIR = "/data/hf/RadixArk--Qwen4-35B-A3B-Dflash2"
PROFILE = "/scratch/src/basalt-slot0-fix/data/profiles/qwen4exp-40x256.prof"
SERVE_SRC = "/scratch/src/basalt-slot0-fix"
SERVER_PY = "/scratch/work/official1263-venv/bin/python"
SPEED_RECEIPT = "/home/lasse/qwen4/bench/speed_receipt.py"
MODEL_ALIAS = "RadixArk--Qwen4-35B-A3B-NVFP4"
EXP_STR = "df2_max_t=40,df2_solo_policy=0,a3b_down_stream_min=65"
NONCE_SEED = "item192-slot0-iterate-v1"
PORT = 24986
BASE_URL = f"http://127.0.0.1:{PORT}/v1"

ENV = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0")


def wait_gpu_idle() -> None:
    for _ in range(60):
        out = subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            text=True,
            env=ENV,
        ).strip()
        if not out:
            return
        time.sleep(0.5)
    raise RuntimeError(f"GPU 0 busy: {out}")


def run_arm(root: Path, arm_tag: str, build_label: str, binary: str, mode: str, cal_cache: Path) -> dict:
    out = root / f"{arm_tag}-{mode}"
    receipt_path = out / "receipt.json"
    residency_path = out / "residency.json"
    if receipt_path.exists() and residency_path.exists():
        print(f"[reuse] {arm_tag}-{mode}", flush=True)
        return {
            "receipt": json.loads(receipt_path.read_text()),
            "residency": json.loads(residency_path.read_text()),
        }
    out.mkdir(parents=True, exist_ok=True)
    spec_flags = ["--spec", "0"] if mode == "plain" else ["--spec", "8", "--dflash2", DF2_DIR]
    cmd = [
        SERVER_PY, "-m", "serve.server",
        "--alias", MODEL_ALIAS,
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "--gpu", "0",
        "--answer-room", "0",
        "--engine-bin", binary,
        "--model", MODEL_FILE,
        "--max-context", "8704",
        "--max-running", "8",
        "--expert-profile", PROFILE,
        "--expert-cache", "10240",
        "--resident-experts",
        "--ple-io", "direct",
        "--kv", "int8",
        "--adapt-swaps", "0",
        "--peer-adapt-swaps", "0",
        "--suffix-draft", "0",
        "--pool-workers", "4",
        "--prefill-cpu-share", "0",
        "--ram-reserve-mib", "4096",
        "--vram-reserve-mib", "6200",
        "--checkpoint-pool-mib", "0",
        "--prompt-cache", "0",
        "--exp", EXP_STR,
        *spec_flags,
    ]
    (out / "command.txt").write_text(shlex.join(cmd) + "\n")
    wait_gpu_idle()

    ready = threading.Event()
    log_state = {"path": None, "offset": 0}
    env = dict(ENV, PYTHONPATH=SERVE_SRC, XDG_CACHE_HOME=str(out / "cache"), PYTHONUNBUFFERED="1")

    with (out / "board.csv").open("w") as board:
        mon = subprocess.Popen(
            [
                "nvidia-smi", "-i", "0",
                "--query-gpu=timestamp,memory.used,clocks.sm,clocks.mem,pstate,power.draw,power.limit,temperature.gpu",
                "--format=csv,noheader,nounits", "-lms", "250",
            ],
            stdout=board, env=ENV,
        )
        server = subprocess.Popen(
            cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, start_new_session=True,
        )

        def _reader():
            with (out / "server.log").open("w", buffering=1) as fh:
                for line in server.stdout:
                    fh.write(line)
                    if "engine log: " in line:
                        p = Path(line.split("engine log: ", 1)[1].strip())
                        log_state["path"] = p
                        log_state["offset"] = p.stat().st_size if p.is_file() else 0
                    if re.search(r"weights\s+loaded, ctx=", line):
                        ready.set()
                ready.set()

        th = threading.Thread(target=_reader, daemon=True)
        th.start()
        try:
            if not ready.wait(timeout=180) or server.poll() is not None or log_state["path"] is None:
                raise RuntimeError(f"Server failed to load in {out}")
            bench = [
                sys.executable, "-u", SPEED_RECEIPT,
                "--base-url", BASE_URL,
                "--model", MODEL_ALIAS,
                "--engine", f"basalt-{build_label}",
                "--quant", "nvfp4",
                "--card", "rtxpro6000",
                "--profile", "iterate",
                "--drafter", "none" if mode == "plain" else "dflash2",
                "--temperature", "0",
                "--cal-cache", str(cal_cache),
                "--prompt-token-tolerance-pct", "1",
                "--nonce-seed", NONCE_SEED,
                "--out", str(receipt_path),
            ]
            (out / "bench-command.txt").write_text(shlex.join(bench) + "\n")
            subprocess.run(bench, check=True, timeout=600, env=ENV)
        finally:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait()
            th.join(timeout=10)
            mon.terminate()
            mon.wait(timeout=10)
            if log_state["path"] is not None and log_state["path"].exists():
                with log_state["path"].open("rb") as fh:
                    fh.seek(log_state["offset"])
                    (out / "engine.log").write_bytes(fh.read())

    eng_log = (out / "engine.log").read_text(errors="replace")
    cache = [int(n) for n in re.findall(r"(?:expert cache |the expert cache \d+ -> )(\d+) slots", eng_log)]
    cpu = [float(n) for n in re.findall(r"([0-9.]+) CPU experts", eng_log)]
    residency = {
        "min_expert_cache_slots": min(cache) if cache else None,
        "max_expert_cache_slots": max(cache) if cache else None,
        "max_cpu_experts": max(cpu, default=0.0),
        "full_10240": bool(cache) and min(cache) == 10240 and not any(cpu),
    }
    residency_path.write_text(json.dumps(residency, indent=2) + "\n")
    receipt = json.loads(receipt_path.read_text())
    # Strip prefill telemetry from summary output (decode and concurrency only)
    for cell in receipt.get("cells", []):
        cell.pop("median_prefill_tok_s", None)
        cell.pop("median_ttft_s", None)
    print(f"Finished {arm_tag}-{mode}: residency={residency}", flush=True)
    return {"receipt": receipt, "residency": residency}


def aggregate_mode(arms_data: dict[str, dict]) -> dict:
    # A1, A2 = baseline 4e74c440; B1, B2 = candidate 54714cdb
    cells_by_key: dict[tuple[str, int], dict[str, dict]] = {}
    for arm, payload in arms_data.items():
        for cell in payload["receipt"]["cells"]:
            key = (cell["workload"], int(cell["concurrency"]))
            cells_by_key.setdefault(key, {})[arm] = cell

    per_cell = {}
    for (wl, c), m in sorted(cells_by_key.items()):
        a_stream = [m["A1"]["median_stream_tok_s"], m["A2"]["median_stream_tok_s"]]
        b_stream = [m["B1"]["median_stream_tok_s"], m["B2"]["median_stream_tok_s"]]
        a_agg = [m["A1"]["median_agg_decode_tok_s"], m["A2"]["median_agg_decode_tok_s"]]
        b_agg = [m["B1"]["median_agg_decode_tok_s"], m["B2"]["median_agg_decode_tok_s"]]
        a_sm, b_sm = statistics.mean(a_stream), statistics.mean(b_stream)
        a_am, b_am = statistics.mean(a_agg), statistics.mean(b_agg)
        per_cell[f"{wl}_c{c}"] = {
            "workload": wl,
            "concurrency": c,
            "prompt_tokens": m["B1"]["median_prompt_tokens"],
            "base_stream_arms": a_stream,
            "cand_stream_arms": b_stream,
            "base_stream_mean": round(a_sm, 2),
            "cand_stream_mean": round(b_sm, 2),
            "stream_delta_pct": round(100.0 * (b_sm - a_sm) / a_sm, 2),
            "base_agg_decode_arms": a_agg,
            "cand_agg_decode_arms": b_agg,
            "base_agg_decode_mean": round(a_am, 2),
            "cand_agg_decode_mean": round(b_am, 2),
            "agg_decode_delta_pct": round(100.0 * (b_am - a_am) / a_am, 2),
        }

    # Concurrency-level means across code + structured
    by_c = {}
    for c in sorted({int(v["concurrency"]) for v in per_cell.values()}):
        sub = [v for v in per_cell.values() if v["concurrency"] == c]
        a_agg = statistics.mean(v["base_agg_decode_mean"] for v in sub)
        b_agg = statistics.mean(v["cand_agg_decode_mean"] for v in sub)
        a_st = statistics.mean(v["base_stream_mean"] for v in sub)
        b_st = statistics.mean(v["cand_stream_mean"] for v in sub)
        by_c[f"c{c}"] = {
            "base_stream_mean": round(a_st, 2),
            "cand_stream_mean": round(b_st, 2),
            "stream_delta_pct": round(100.0 * (b_st - a_st) / a_st, 2),
            "base_agg_decode_mean": round(a_agg, 2),
            "cand_agg_decode_mean": round(b_agg, 2),
            "agg_decode_delta_pct": round(100.0 * (b_agg - a_agg) / a_agg, 2),
        }

    return {
        "per_cell": per_cell,
        "by_concurrency": by_c,
        "all_resident_10240": all(v["residency"]["full_10240"] for v in arms_data.values()),
        "peak_vram_mib": {k: v["receipt"]["peak_vram_mib"] for k, v in arms_data.items()},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--base-bin", required=True)
    ap.add_argument("--cand-bin", required=True)
    args = ap.parse_args()

    args.root.mkdir(parents=True, exist_ok=True)
    cal_cache = args.root / "cal_cache.json"
    arms = [
        ("A1", "4e74c440", args.base_bin),
        ("B1", "54714cdb", args.cand_bin),
        ("B2", "54714cdb", args.cand_bin),
        ("A2", "4e74c440", args.base_bin),
    ]

    summary = {
        "schema": "item192-arm-b-iterate-abba/1",
        "hardware": "NVIDIA RTX PRO 6000 Blackwell 96 GB (sm_120)",
        "collaborators": [
            "Lasse (Maxrio9 / @lasse_ai)",
            "Niklas Lenz (Nipale-ai / @niklaslenz_ai)",
        ],
        "profile": "iterate",
        "scope": ["decode", "concurrency"],
        "prefill_excluded": True,
        "exp": EXP_STR,
        "nonce_seed": NONCE_SEED,
        "modes": {},
    }

    for mode in ("df2", "plain"):
        arms_data = {}
        for arm_tag, label, binary in arms:
            arms_data[arm_tag] = run_arm(args.root, arm_tag, label, binary, mode, cal_cache)
        summary["modes"][mode] = aggregate_mode(arms_data)

    (args.root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("ARM B ITERATE ABBA SUMMARY:", json.dumps(summary["modes"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
