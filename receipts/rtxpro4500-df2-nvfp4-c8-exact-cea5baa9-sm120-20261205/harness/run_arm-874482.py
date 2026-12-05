#!/usr/bin/env python3
"""Item #278 ABBA arm runner (forked from Item #276) on RTX PRO 4500 box (RTX PRO 4500 32 GB, sm_120a).

One fresh server per arm (A = RC2 6278d542, B = cea5baa9; same toolchain). Both arms run the NVFP4 DFlash 2 engine
(--dflash2 DIR, default width; the local pack has no bundled dflash2 section, so this is the engine cea5baa9's auto
default selects) with --exp a3b_down_stream_min=65,df2_max_t=8, --kv int8 --prompt-cache 0 --answer-room 0.
Per workload (prose, code, conv, structured) and concurrency (1, 4, 8) one bench/speed_receipt.py --profile iterate
call (8K, --calibrate-prompts, 2 reps, 200 tok). The engine log slice per call gives dl and verify step ms.
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path

QB = Path("./qwen4-basalt/qwen4-basalt")
HERE = Path(__file__).resolve().parent
SERVE_PY = str(QB.parent / "local-ai-experiments/models/raon-20261126-venv/bin/python")
LAUNCH_CAPTURE = str(QB / "item103-rc1-4e74c440/launch_capture.py")
SPEED_RECEIPT = str(HERE / "speed_receipt.py")
MODEL = str(QB / "Qwen4-35B-A3B-NVFP4.basalt")
PROFILE = str(QB / "qwen4exp-40x256.prof")
DF2_DIR = str(QB / "dflash2")
ALIAS = "RadixArk--Qwen4-35B-A3B-NVFP4"
EXP_STR = "a3b_down_stream_min=65,df2_max_t=8"
MODES = {
    "df2": (["--dflash2", DF2_DIR], "dflash2"),
    "spec0": (["--spec", "0"], "none"),
}
LINE = re.compile(r"prompt (\d+) tokens .*? (\d+) generated in (\d+) ms .*?drafts accepted (\d+) of (\d+)")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wait_gpu_idle(timeout_s: int = 90) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        out = subprocess.check_output(["nvidia-smi", "--id=0", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
        if not out:
            return
        time.sleep(0.5)
    raise RuntimeError("GPU 0 still busy")


def wait_ready(port: int, proc: subprocess.Popen, log: Path, timeout: int = 600) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early rc={proc.returncode}: {log.read_text(errors='replace')[-1500:]}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError(f"server not ready after {timeout}s")


def chat(port: int, content: str, max_tokens: int) -> dict:
    body = json.dumps({"model": ALIAS, "temperature": 0, "max_tokens": max_tokens,
                       "messages": [{"role": "user", "content": content}]}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read())


def engine_log_path(srv_log: Path, timeout: float = 30) -> Path | None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        m = re.search(r"engine log:\s+(\S+)", srv_log.read_text(errors="replace"))
        if m and Path(m.group(1)).exists():
            return Path(m.group(1))
        time.sleep(0.5)
    return None


def spec_stats(text: str, min_prompt: int = 7000, min_gen: int = 50) -> dict:
    rows = []
    for m in LINE.finditer(text):
        p, g, ms, acc, off = map(int, m.groups())
        if p < min_prompt or g < min_gen:      # skip calibration probes / sanity
            continue
        passes = max(g - acc, 1)
        rows.append({"gen": g, "decode_ms": ms, "acc": acc, "off": off, "passes": passes})
    if not rows:
        return {"requests": 0}
    gen = sum(r["gen"] for r in rows)
    passes = sum(r["passes"] for r in rows)
    off = sum(r["off"] for r in rows)
    return {
        "requests": len(rows),
        "dl": round(gen / passes, 4),
        "median_dl": round(statistics.median(r["gen"] / r["passes"] for r in rows), 4),
        "accept_rate": round(sum(r["acc"] for r in rows) / off, 4) if off else None,
        "verify_step_ms": round(statistics.median(r["decode_ms"] / r["passes"] for r in rows), 3),
        "ms_per_token": round(statistics.median(r["decode_ms"] / r["gen"] for r in rows), 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--engine-bin", type=Path, required=True)
    ap.add_argument("--serve-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=sorted(MODES), required=True)
    ap.add_argument("--cal-cache", type=Path, required=True)
    ap.add_argument("--port", type=int, default=25278)
    ap.add_argument("--engine-label", required=True)
    ap.add_argument("--nonce-seed", default="item278-cea5baa9-abba-sm120")
    ap.add_argument("--workloads", default="prose,code,conv,structured")
    ap.add_argument("--concurrency", default="1,4,8")
    a = ap.parse_args()

    out = a.out_dir
    if (out / "done").exists():
        print(f"ARM {out.name} cached", flush=True)
        return 0
    out.mkdir(parents=True, exist_ok=True)
    (out / "cache").mkdir(exist_ok=True)
    (out / "engine.sha256").write_text(f"{sha256_file(a.engine_bin)}  {a.engine_bin}\n")
    git_head = subprocess.run(["git", "-C", str(a.serve_dir), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    mflags, drafter = MODES[a.mode]
    cmd = [
        SERVE_PY, LAUNCH_CAPTURE, str(a.serve_dir), str(a.engine_bin), str(out / "wire.log"),
        "--alias", ALIAS, "--host", "127.0.0.1", "--port", str(a.port), "--gpu", "0",
        "--answer-room", "0",
        "--model", MODEL, "--max-context", "8848",
        "--expert-profile", PROFILE, "--expert-cache", "10240", "--resident-experts",
        "--ple-io", "direct", "--kv", "int8",
        "--adapt-swaps", "0", "--peer-adapt-swaps", "0", "--suffix-draft", "0",
        "--pool-workers", "4", "--prefill-cpu-share", "0",
        "--ram-reserve-mib", "4096", "--vram-reserve-mib", "1024", "--checkpoint-pool-mib", "0",
        "--max-running", "8", "--prompt-cache", "0",
        *mflags, "--exp", EXP_STR,
    ]
    (out / "launch.json").write_text(json.dumps({"mode": a.mode, "cmd": cmd, "serve_git_head": git_head}, indent=2) + "\n")
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{QB}/overlay/lib64"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["XDG_CACHE_HOME"] = str(out / "cache")
    env["CUDA_CACHE_PATH"] = f"{QB}/cache/cuda"
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    wait_gpu_idle()
    board = subprocess.Popen(
        ["nvidia-smi", "--id=0", "--query-gpu=timestamp,memory.used,clocks.sm,clocks.mem,pstate,power.draw,power.limit,temperature.gpu",
         "--format=csv,noheader,nounits", "-lms", "1000"],
        stdout=(out / "board.csv").open("w"), stderr=subprocess.DEVNULL, start_new_session=True)
    srv_log = out / "server.log"
    srv = subprocess.Popen(cmd, stdout=srv_log.open("w"), stderr=subprocess.STDOUT, env=env, start_new_session=True)
    rc = 97
    t0 = time.monotonic()
    stats: dict = {"mode": a.mode, "flags": mflags, "cells": {}}
    elog = None
    try:
        wait_ready(a.port, srv, srv_log)
        elog = engine_log_path(srv_log)
        txt = srv_log.read_text(errors="replace") + (elog.read_text(errors="replace") if elog else "")
        stats["all_resident"] = "every expert is resident" in txt
        m = re.search(r"drafter: (DFlash 2.*|the pack.*)", elog.read_text(errors="replace") if elog else "")
        stats["drafter_line"] = m.group(1).strip()[:200] if m else None
        (out / "sanity.json").write_text(json.dumps(chat(a.port, "What is the capital of France? Answer in one short sentence.", 32)) + "\n")
        rc = 0
        for wl in a.workloads.split(","):
            for c in a.concurrency.split(","):
                tag = f"{wl}_c{c}"
                pos = elog.stat().st_size if elog else 0
                args = [SERVE_PY, SPEED_RECEIPT, "--base-url", f"http://127.0.0.1:{a.port}/v1", "--model", ALIAS,
                        "--engine", a.engine_label, "--quant", "nvfp4", "--card", "rtxpro4500", "--drafter", drafter,
                        "--profile", "iterate", "--calibrate-prompts", "--workloads", wl, "--concurrency", c,
                        "--temperature", "0", "--nonce-seed", a.nonce_seed, "--active-bytes-gb", "2.1", "--hw-bw-gbs", "745.0",
                        "--cal-cache", str(a.cal_cache), "--out", str(out / f"receipt_{tag}.json")]
                with (out / f"bench_{tag}.log").open("w") as bf:
                    r = subprocess.run(args, stdout=bf, stderr=subprocess.STDOUT).returncode
                rc = rc or r
                time.sleep(0.5)  # let the engine flush its per-request lines
                sl = ""
                if elog:
                    with elog.open("rb") as fh:
                        fh.seek(pos)
                        sl = fh.read().decode(errors="replace")
                cell = spec_stats(sl)
                try:
                    rec = json.loads((out / f"receipt_{tag}.json").read_text())
                    rc_cell = rec["cells"][0]
                    cell.update({k: rc_cell.get(k) for k in ("median_stream_tok_s", "median_agg_decode_tok_s", "median_agg_tok_s",
                                                             "median_prompt_tokens", "valid")})
                except Exception as e:  # noqa: BLE001
                    cell["receipt_error"] = repr(e)
                    rc = rc or 3
                stats["cells"][tag] = cell
                print(f"  {a.mode} {tag}: {json.dumps(cell)}", flush=True)
        if rc == 0:
            (out / "done").write_text("ok\n")
    finally:
        (out / "arm_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
        for p in (srv, board):
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
        if elog and elog.exists():
            (out / "engine.log").write_text(elog.read_text(errors="replace"))
    print(f"ARM {out.name} ({a.mode}) rc={rc} elapsed={time.monotonic() - t0:.1f}s", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
