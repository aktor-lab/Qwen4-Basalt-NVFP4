#!/usr/bin/env python3
"""Item #254 cold A(6278d542 default)->B(736b4dec new default)->A arm runner on DGX Spark #2 (sm_121a).

Each arm boots a fresh cold basalt serve.server wrapped in memguard.sh 2.5 GiB soft / 4s / 1.0 GiB hard,
with IDENTICAL server flags (no df2_c4_cap override), and runs two speed_receipt.py sweeps:
  1. short (DecodeBench-matched): ~80-tok short code/prose prompts, c=1,2,4,8, 400 tok, 2 reps, T=0
  2. 8k (--profile iterate): calibrated 8192-tok code/structured prompts, c=1,2,4,8, 200 tok, 2 reps, T=0
Prefill is skipped.

Equal collaborators: Lasse (Maxrio9 / @lasse_ai) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HOME = Path.home()
PYTHON = str(HOME / "qwen4-work/item19/venv/bin/python")
MODEL = str(HOME / "qwen4-work/models/Qwen4-35B-A3B-NVFP4.basalt")
DRAFTER = str(HOME / "qwen4-fitq/models/RadixArk--Qwen4-35B-A3B-Dflash2")
SERVE_DIR = HOME / "qwen4-work/wt-item254-736b4dec"
PROFILE = str(SERVE_DIR / "data/profiles/qwen4exp-40x256.prof")
SPEED_RECEIPT = str(HOME / "qwen4/bench/speed_receipt.py")
MEMGUARD = str(HOME / "qwen4/fleet/memguard.sh")

EXP_STR = "a3b_down_stream_min=65,q80p_2048=1"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def wait_ready(port: int, proc: subprocess.Popen, timeout: int = 600) -> None:
    url = f"http://127.0.0.1:{port}/v1/models"
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError(f"server not ready after {timeout}s")


def capture_sys_stats(prefix: Path) -> None:
    mem_lines = [
        l for l in Path("/proc/meminfo").read_text().splitlines()
        if l.startswith(("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"))
    ]
    vm_lines = [l for l in Path("/proc/vmstat").read_text().splitlines() if l.startswith("pswp")]
    prefix.with_suffix(".meminfo").write_text("\n".join(mem_lines) + "\n")
    prefix.with_suffix(".vmstat").write_text("\n".join(vm_lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--engine-bin", required=True)
    ap.add_argument("--engine-label", required=True)
    ap.add_argument("--cal-cache", type=Path, required=True)
    ap.add_argument("--port", type=int, default=18254)
    args = ap.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    bin_path = Path(args.engine_bin)
    (out / "engine.sha256").write_text(f"{sha256_file(bin_path)}  {bin_path}\n")
    (out / "exp.txt").write_text(EXP_STR + "\n")
    capture_sys_stats(out / "before")

    cmd = [
        PYTHON, "-m", "serve.server",
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "--model", MODEL,
        "--alias", "qwen4",
        "--engine-bin", str(bin_path),
        "--max-running", "32",
        "--max-context", "8848",
        "--expert-cache", "10240",
        "--expert-profile", PROFILE,
        "--vram-elastic",
        "--adapt-swaps", "0",
        "--peer-adapt-swaps", "0",
        "--prompt-cache", "0",
        "--answer-room", "0",
        "--kv", "int8",
        "--ple-io", "mapped",
        "--suffix-draft", "0",
        "--spec", "8",
        "--dflash2", DRAFTER,
        "--exp", EXP_STR,
    ]
    (out / "launch.json").write_text(json.dumps(cmd, indent=2) + "\n")

    env = dict(os.environ)
    env["PYTHONPATH"] = str(SERVE_DIR)
    srv_log = (out / "server.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd, cwd=str(SERVE_DIR), stdout=srv_log, stderr=subprocess.STDOUT,
        env=env, start_new_session=True,
    )

    mg_pidfile = out / "memguard.pid"
    subprocess.run(
        [MEMGUARD, "start", f"pid:{proc.pid}", "2.5", str(out / "memguard.log"), str(mg_pidfile), "4", "1.0"],
        check=True,
    )

    stop = [False]
    telemetry_rows: list[str] = ["ts,rss_kib,memavail_kib,gpu_util,gpu_temp,power_w"]

    def sampler() -> None:
        peak = 0
        minavail = 10**12
        while not stop[0]:
            try:
                sid = os.getsid(proc.pid)
                rss = 0
                for pd in os.listdir("/proc"):
                    if not pd.isdigit():
                        continue
                    try:
                        if os.getsid(int(pd)) != sid:
                            continue
                        for line in open(f"/proc/{pd}/status"):
                            if line.startswith("VmRSS:"):
                                rss += int(line.split()[1])
                                break
                    except (OSError, ValueError):
                        continue
                avail = int(next(x for x in open("/proc/meminfo") if x.startswith("MemAvailable")).split()[1])
                peak = max(peak, rss)
                minavail = min(minavail, avail)
                (out / "peak_rss_kib").write_text(f"{peak}\n")
                (out / "min_memavail_kib").write_text(f"{minavail}\n")
                sm = subprocess.run(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=3, check=False,
                )
                g_util, g_temp, g_pwr = ("", "", "")
                if sm.returncode == 0 and sm.stdout.strip():
                    parts = [p.strip() for p in sm.stdout.strip().splitlines()[0].split(",")]
                    if len(parts) >= 3:
                        g_util, g_temp, g_pwr = parts[0], parts[1], parts[2]
                telemetry_rows.append(f"{time.time():.1f},{rss},{avail},{g_util},{g_temp},{g_pwr}")
            except Exception:
                pass
            time.sleep(2.0)

    t_samp = threading.Thread(target=sampler, daemon=True)
    t_samp.start()

    rc = 97
    common = [
        PYTHON, SPEED_RECEIPT,
        "--base-url", f"http://127.0.0.1:{args.port}/v1",
        "--model", "qwen4",
        "--engine", args.engine_label,
        "--quant", "nvfp4",
        "--card", "DGX Spark #2",
        "--drafter", "dflash2-nvfp4",
        "--temperature", "0.0",
        "--nonce-seed", "item254",
    ]
    sweeps = [
        (
            "short",
            [
                "--contexts", "128",
                "--no-calibrate-prompts",
                "--no-verify-prompt-tokens",
                "--workloads", "code,prose",
                "--concurrency", "1,2,4,8",
                "--max-tokens", "400",
                "--reps", "2",
            ],
        ),
        (
            "8k",
            [
                "--profile", "iterate",
                "--concurrency", "1,2,4,8",
                "--calibrate-prompts",
                "--cal-cache", str(args.cal_cache),
            ],
        ),
    ]
    try:
        t0 = time.monotonic()
        wait_ready(args.port, proc)
        print(f"[{args.engine_label}] server ready in {time.monotonic() - t0:.1f}s", flush=True)
        rc = 0
        for sw_name, sw_args in sweeps:
            t_sw = time.monotonic()
            with (out / f"bench_{sw_name}.log").open("w", encoding="utf-8") as bf:
                r = subprocess.run(
                    common + sw_args + ["--out", str(out / f"receipt_{sw_name}.json")],
                    stdout=bf, stderr=subprocess.STDOUT,
                ).returncode
            print(f"[{args.engine_label}] sweep {sw_name} rc={r} in {time.monotonic() - t_sw:.1f}s", flush=True)
            rc = rc or r
    except Exception as exc:
        (out / "error.txt").write_text(f"{exc}\n")
        print(f"[{args.engine_label}] ERROR: {exc}", file=sys.stderr, flush=True)
    finally:
        stop[0] = True
        t_samp.join(timeout=5)
        (out / "telemetry.csv").write_text("\n".join(telemetry_rows) + "\n")
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
        subprocess.run([MEMGUARD, "stop", str(mg_pidfile)], check=False)
        srv_log.close()
        capture_sys_stats(out / "after")
        m = re.search(r"engine log: (\S+)", (out / "server.log").read_text(errors="replace"))
        if m and os.path.exists(m.group(1)):
            shutil.copy(m.group(1), out / "engine.log")
    return rc


if __name__ == "__main__":
    sys.exit(main())
